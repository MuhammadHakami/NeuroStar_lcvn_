"""The decision: which of the head's own candidate trajectories to submit.

The head gives a distribution over trajectories. The submitted one is the candidate with the
highest expected official score when the truth is drawn from that same distribution (minimum
Bayes risk), computed with the GPU scorer. Nothing here looks at an episode's identity.
"""

from __future__ import annotations

import torch

from worldnav import metric_gpu, tokens


@torch.no_grad()
def candidates(model, catalog, groups, n, temperature=1.0):
    """-> poses [B, n, 65, 3], pose counts [B, n]."""
    answers, steps = model.sample(groups, n, temperature)
    poses, count = catalog.render(answers, steps)
    batch = poses.shape[0] // n
    return poses.view(batch, n, *poses.shape[1:]), count.view(batch, n)


@torch.no_grad()
def expected_scores(poses, count, ref_poses=None, ref_count=None, pairs=250_000):
    """[B, n] mean official score of each candidate when the truth is each reference of its episode.

    References default to the candidates themselves.
    """
    if ref_poses is None:
        ref_poses, ref_count = poses, count
    batch, n = count.shape
    m = ref_count.shape[1]
    cand = metric_gpu.Curves(poses.flatten(0, 1), count.flatten())
    refs = metric_gpu.Curves(ref_poses.flatten(0, 1), ref_count.flatten())
    out = torch.empty(batch, n, device=poses.device)
    chunk = max(1, pairs // (n * m))
    for start in range(0, batch, chunk):
        base = torch.arange(start, min(start + chunk, batch), device=poses.device)[:, None, None]
        pred = (base * n + torch.arange(n, device=poses.device)[None, :, None]).expand(-1, n, m).flatten()
        ref = (base * m + torch.arange(m, device=poses.device)[None, None, :]).expand(-1, n, m).flatten()
        out[start:start + chunk] = metric_gpu.score(cand.take(pred), refs.take(ref)).view(-1, n, m).mean(2).float()
    return out


def heading_variants(poses, count):
    """Extra candidates: every sampled path again with a calmer heading.

    A sampled heading carries the per-tick noise of the recorded headings; whether repeating that
    noise pays is for the expected score to decide, so each path is also offered with its heading
    (a) following the travel direction, (b) held at the initial heading, (c) smoothed over 5 poses.
    -> poses [B, 4n, T, 3], counts [B, 4n]
    """
    xy, yaw = poses[..., :2], poses[..., 2]
    move = xy[:, :, 1:] - xy[:, :, :-1]
    steps = move.shape[2]
    moving = move.norm(dim=-1) > 1e-6
    index = torch.where(moving, torch.arange(steps, device=poses.device).expand_as(moving), -1).cummax(2).values
    direction = torch.atan2(move[..., 1], move[..., 0])
    direction = torch.where(index >= 0, direction.gather(2, index.clamp_min(0)), torch.zeros_like(direction))
    turn = torch.cat([direction[:, :, :1], tokens.wrap(direction[:, :, 1:] - direction[:, :, :-1])], 2)
    travel = torch.cat([torch.zeros_like(yaw[:, :, :1]), turn.cumsum(2)], 2)                  # unwrapped, starts at 0
    valid = torch.arange(yaw.shape[2], device=poses.device) < count[..., None]
    last = (count - 1).clamp_min(0)[..., None]
    hold = lambda y: torch.where(valid, y, y.gather(2, last))                                 # padding repeats the last pose
    padded = torch.nn.functional.pad(hold(yaw).flatten(0, 1)[:, None], (2, 2), mode='replicate')
    smooth = torch.nn.functional.avg_pool1d(padded, 5, 1).view_as(yaw)
    smooth = smooth - smooth[:, :, :1]
    out = [poses] + [torch.cat([xy, hold(y)[..., None]], -1) for y in (travel, torch.zeros_like(yaw), smooth)]
    return torch.cat(out, 1), count.repeat(1, 4)


@torch.no_grad()
def clip_rule(poses, count, far=10.0, near=5.0, cap=20, longest=31):
    """Re-cut every path where a TartanDrive clip ends. poses [B, n, T, 3], count [B, n] -> the same shapes.

    The released TartanDrive clips are cut by distance, not by content (~95% of the 1,500 clips):
    the last pose within `far` metres of travel; if that is `cap` poses or more, pose `cap` when it
    has covered `near` metres, otherwise the first pose that has (at most `longest` poses).
    The head's own stops smear this, so its speed is kept and its stop is replaced by the rule.
    A path that stops too early is continued straight at the mean of its last three steps.
    """
    T = poses.shape[2]
    t = torch.arange(T, device=poses.device)
    last = (count - 1).clamp_min(1)[..., None]
    before = (last - 3).clamp_min(0)
    at = lambda i: poses.gather(2, i[..., None].expand(-1, -1, 1, 3)).squeeze(2)
    end = at(last)
    step = (end[..., :2] - at(before)[..., :2]) / (last - before)
    valid = t < count[..., None]
    onward = end[..., None, :2] + step[..., None, :] * (t - last).clamp_min(0)[..., None]
    xy = torch.where(valid[..., None], poses[..., :2], onward)
    yaw = torch.where(valid, poses[..., 2], end[..., 2:])
    travelled = torch.cat([torch.zeros_like(yaw[:, :, :1]), (xy[:, :, 1:] - xy[:, :, :-1]).norm(dim=-1).cumsum(2)], 2)
    within = (travelled <= far).sum(2)
    covered = travelled >= near
    reach = torch.where(covered.any(2), covered.float().argmax(2) + 1, longest).clamp(max=longest)
    new = torch.where(within < cap, within, torch.where(covered[:, :, cap - 1], cap, reach)).clamp_min(2)
    out = torch.cat([xy, yaw[..., None]], -1)
    final = out.gather(2, (new - 1)[..., None, None].expand(-1, -1, 1, 3))
    return torch.where((t < new[..., None])[..., None], out, final), new        # padding repeats the last pose, as the sampler's does


@torch.no_grad()
def rescaled(poses, count, scales):
    """Every path again at other lengths (positions scaled about the start, heading kept), within the step limit."""
    step = (poses[:, :, 1:, :2] - poses[:, :, :-1, :2]).norm(dim=-1).amax(2)
    limit = 0.999 * tokens.MAX_STEP_LENGTH / step.clamp_min(1e-9)
    out = [torch.cat([poses[..., :2] * torch.clamp(limit, max=s)[..., None, None], poses[..., 2:]], -1) for s in scales]
    return torch.cat(out, 1), count.repeat(1, len(scales))


@torch.no_grad()
def pick(poses, count, headings='smooth', pairs=250_000, refs=None, scales=(1.0,)):
    """The decision. poses [B, n, T, 3], count [B, n] are the belief (samples) -> chosen poses [B, T, 3], counts [B].

    `headings` selects the candidates:
      'sampled'  the samples as drawn;
      'smooth'   the sampled paths with their heading smoothed over 5 poses (default: on held-out
                 data it equals 'sampled' in-domain and is +2.3 on TartanDrive, where recorded
                 headings are far calmer than the head's samples);
      'all'      sampled, travel-direction, held and smoothed headings of every path.
    Variants share their path, so the position terms of the score are computed once per path.
    `scales` adds every sampled path at other lengths as candidates; the belief stays the samples.
    """
    n = count.shape[1]
    if refs is not None and refs < n:            # expected score over a random subset of the belief (cost ~ candidates x refs)
        keep = torch.randperm(n, generator=torch.Generator().manual_seed(0))[:refs].to(poses.device)
        ref_poses, ref_count = poses[:, keep], count[:, keep]
    else:
        ref_poses, ref_count = poses, count
    m = ref_count.shape[1]
    if tuple(scales) != (1.0,):
        poses, count = rescaled(poses, count, scales)
        n = count.shape[1]
    if headings == 'sampled':
        best = expected_scores(poses, count, ref_poses, ref_count, pairs=pairs).argmax(1)
        rows = torch.arange(len(best), device=best.device)
        return poses[rows, best], count[rows, best]
    cand, cand_n = heading_variants(poses, count)
    if headings == 'smooth':
        cand, cand_n = cand[:, 3 * n:], cand_n[:, 3 * n:]
    batch, kinds = count.shape[0], cand_n.shape[1] // n
    paths = metric_gpu.Curves(poses.flatten(0, 1), count.flatten())
    belief = metric_gpu.Curves(ref_poses.flatten(0, 1), ref_count.flatten())
    alts = metric_gpu.Curves(cand.flatten(0, 1), cand_n.flatten())
    expected = torch.empty(batch, kinds * n, device=poses.device)
    at, bt = torch.arange(n, device=poses.device), torch.arange(m, device=poses.device)
    chunk = max(1, pairs // (kinds * n * m))
    for start in range(0, batch, chunk):
        base = torch.arange(start, min(start + chunk, batch), device=poses.device)[:, None, None]
        pred = (base * n + at[None, :, None]).expand(-1, n, m).flatten()
        ref = (base * m + bt[None, None, :]).expand(-1, n, m).flatten()
        route, sr, ate, rpe = (t.view(-1, 1, n, m) for t in metric_gpu.path_terms(paths.take(pred), belief.take(ref)))
        variant = (base[:, None] * kinds * n + torch.arange(kinds, device=poses.device)[None, :, None, None] * n
                   + at[None, None, :, None]).expand(-1, kinds, n, m).flatten()
        heading = metric_gpu.heading_term(alts.take(variant), belief.take(ref.view(-1, 1, n, m).expand(-1, kinds, n, m).flatten())).view(-1, kinds, n, m)
        expected[start:start + chunk] = metric_gpu.combine(route, sr, ate, rpe, heading).mean(3).flatten(1).float()
    best = expected.argmax(1)
    rows = torch.arange(batch, device=poses.device)
    return cand[rows, best], cand_n[rows, best]


@torch.no_grad()
def choose(model, catalog, groups, n=64, temperature=1.0, headings='smooth'):
    """Sample the belief, then decide -> chosen poses [B, 65, 3], counts [B], and the samples."""
    poses, count = candidates(model, catalog, groups, n, temperature)
    return (*pick(poses, count, headings), (poses, count))


def mirrored(poses):
    """Poses of the left-right mirrored world, or back again."""
    return poses * torch.tensor([1.0, -1.0, -1.0], device=poses.device, dtype=poses.dtype)


@torch.no_grad()
def against_truth(poses, count, truth_poses, truth_count):
    """[B, n] official score (GPU approximation) of every candidate against the episode's truth."""
    batch, n = count.shape
    pred = metric_gpu.Curves(poses.flatten(0, 1), count.flatten())
    ref = metric_gpu.Curves(truth_poses, truth_count)
    out = []
    for start in range(0, batch * n, 250_000):
        index = torch.arange(start, min(start + 250_000, batch * n), device=poses.device)
        out.append(metric_gpu.score(pred.take(index), ref.take(index // n)).float())
    return torch.cat(out).view(batch, n)
