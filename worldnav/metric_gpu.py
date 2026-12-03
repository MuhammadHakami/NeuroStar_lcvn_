"""Batched GPU approximation of the WorldNav metric (see `metric.py` for the exact port).

Differences from the exact metric, all controlled by sample counts:
  * continuous Frechet -> discrete Frechet on `m` points resampled uniformly in arc length
    (an upper bound, so route fidelity is slightly pessimistic);
  * the heading and turn integrals use the midpoint rule on `q` samples.

    python -m worldnav.metric_gpu      # accuracy check against the exact metric on real data
"""

from __future__ import annotations

import math

import torch

INF = float('inf')


def pad_last(poses: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
    """Repeat the last valid pose through the padding, so padded steps have no motion and no turn."""
    index = torch.arange(poses.shape[1], device=poses.device)[None].minimum(length[:, None] - 1)
    return poses.gather(1, index[..., None].expand(-1, -1, poses.shape[2]))


class Curves:
    """Per-trajectory quantities shared by every pair the trajectory takes part in."""

    def __init__(self, poses: torch.Tensor, length: torch.Tensor, m: int = 48, dtype=torch.float32):
        poses = pad_last(poses.to(dtype), length)
        self.length = length
        self.xy, self.yaw = poses[..., :2], poses[..., 2]
        step = (self.xy[:, 1:] - self.xy[:, :-1]).norm(dim=-1)
        self.arc = torch.cat([torch.zeros_like(step[:, :1]), step.cumsum(1)], 1)            # [N, T]
        self.turn = torch.cat([torch.zeros_like(step[:, :1]), (self.yaw[:, 1:] - self.yaw[:, :-1]).abs().cumsum(1)], 1)
        self.total, self.total_turn = self.arc[:, -1], self.turn[:, -1]
        self.span = (self.xy - self.xy[:, :1]).norm(dim=-1).amax(1)
        grid = self.total[:, None] * torch.linspace(0, 1, m, device=poses.device, dtype=poses.dtype)
        self.samples = _at(self.arc, self.xy, grid)[0].float()                                # [N, m, 2]

    def __len__(self):
        return self.xy.shape[0]

    def take(self, index: torch.Tensor) -> 'Curves':
        out = object.__new__(Curves)
        for name, value in vars(self).items():
            setattr(out, name, value[index])
        return out


def _at(cum: torch.Tensor, values: torch.Tensor, at: torch.Tensor):
    """Piecewise-linear `values` [B, T, ...] at parameter `at` [B, Q] along cumulative `cum` [B, T].

    Returns (values, step index, inside) where `inside` is False past the end of the curve.
    Zero-length steps are skipped, exactly as the official piece lists do.
    """
    steps = cum.shape[1] - 1
    index = torch.searchsorted(cum[:, 1:].contiguous(), at.contiguous(), right=True)
    inside = index < steps
    index = index.clamp(max=steps - 1)
    lo, hi = cum.gather(1, index), cum.gather(1, index + 1)
    frac = ((at - lo) / (hi - lo).clamp_min(1e-30)).clamp(0, 1)
    frac = torch.where(inside, frac, torch.ones_like(frac))
    if values.dim() == 3:
        gather = index[..., None].expand(-1, -1, values.shape[2])
        v0, v1 = values.gather(1, gather), values.gather(1, gather + 1)
        return v0 + (v1 - v0) * frac[..., None], index, inside
    v0, v1 = values.gather(1, index), values.gather(1, index + 1)
    return v0 + (v1 - v0) * frac, index, inside


def discrete_frechet(p: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Discrete Frechet distance of point sequences [B, M, 2] by an anti-diagonal sweep."""
    b, m = p.shape[0], p.shape[1]
    dist = torch.cdist(p, r, compute_mode='donot_use_mm_for_euclid_dist')  # exact zeros for identical points                                        # [B, M, M]
    before = dist.new_full((b, m + 1), INF)                            # diagonal d-1, slot 0 is a wall
    before2 = dist.new_full((b, m + 1), INF)                           # diagonal d-2
    for d in range(2 * m - 1):
        i = torch.arange(max(0, d - m + 1), min(d, m - 1) + 1, device=p.device)
        here = dist[:, i, d - i]
        if d:
            best = torch.minimum(torch.minimum(before[:, i + 1], before[:, i]), before2[:, i])
            here = torch.maximum(here, best)
        current = dist.new_full((b, m + 1), INF)
        current[:, i + 1] = here
        before2, before = before, current
    return before[:, m]


def path_terms(pred: Curves, ref: Curves):
    """The terms that only need positions: (full-route fidelity, SR, ATE, RPE) for aligned pairs."""
    dt = pred.xy.dtype
    frechet = discrete_frechet(pred.samples, ref.samples).to(dt)
    solid = ref.span > 1e-12                     # a reference that never leaves its start uses the official fallbacks
    route = torch.where(solid, (1 - frechet / ref.span.clamp_min(1e-12)).clamp_min(0), torch.exp(-frechet / 0.025))
    route = route * torch.where(pred.total > 1e-12, (ref.total / pred.total.clamp_min(1e-12)).clamp(max=1), 1.0)
    # padding repeats the last pose, which is the official clamp of the prediction index
    count = (ref.length - 1).clamp_min(1).to(dt)
    mask = (torch.arange(1, ref.xy.shape[1], device=ref.xy.device)[None] < ref.length[:, None]).to(dt)
    gap = ((pred.xy[:, 1:] - ref.xy[:, 1:]) ** 2).sum(-1)
    ate = ((gap * mask).sum(1) / count).sqrt()
    move_gap = (((pred.xy[:, 1:] - pred.xy[:, :-1]) - (ref.xy[:, 1:] - ref.xy[:, :-1])) ** 2).sum(-1)
    rpe = ((move_gap * mask).sum(1) / count).sqrt()
    rows = torch.arange(len(ref), device=ref.xy.device)
    goal, final = ref.xy[rows, ref.length - 1], pred.xy[rows, pred.length - 1]
    sr = ((final - goal).norm(dim=-1) < (ref.total / count).clamp_min(1.5)).to(dt)
    return route, sr, ate, rpe


def heading_term(pred: Curves, ref: Curves, q: int = 96) -> torch.Tensor:
    """Heading-and-turn fidelity for aligned pairs."""
    dt = pred.xy.dtype
    rows = torch.arange(len(ref), device=ref.xy.device)
    solid = ref.span > 1e-12
    # ---- heading while moving
    mid = (torch.arange(q, device=ref.xy.device, dtype=dt) + 0.5) / q
    reach = torch.maximum(pred.total, ref.total)
    at = reach[:, None] * mid
    yaw_gap = _at(pred.arc, pred.yaw, at)[0] - _at(ref.arc, ref.yaw, at)[0]
    final_gap = pred.yaw[rows, pred.length - 1] - ref.yaw[rows, ref.length - 1]
    movement = torch.where(ref.total > 1e-12, ((1 - yaw_gap.cos()) / 2).mean(1) * reach / ref.total.clamp_min(1e-12),
                           (1 - final_gap.cos()) / 2)
    # ---- turns, matched by cumulative turn amount
    most = torch.maximum(pred.total_turn, ref.total_turn)
    at = most[:, None] * mid
    p_xy, p_i, p_in = _at(pred.turn, pred.xy, at)
    r_xy, r_i, r_in = _at(ref.turn, ref.xy, at)
    p_yaw, r_yaw = _at(pred.turn, pred.yaw, at)[0], _at(ref.turn, ref.yaw, at)[0]
    p_sign = (pred.yaw.gather(1, p_i + 1) - pred.yaw.gather(1, p_i)).sign()
    r_sign = (ref.yaw.gather(1, r_i + 1) - ref.yaw.gather(1, r_i)).sign()
    scale = torch.where(solid, ref.span, torch.ones_like(ref.span))[:, None]
    agree = torch.exp(-((p_xy - r_xy) ** 2).sum(-1) / scale ** 2) * (1 + (p_yaw - r_yaw).cos()) / 2
    loss = torch.where(p_in & r_in & (p_sign == r_sign), 1 - agree, torch.ones_like(agree))
    turn_cost = loss.mean(1) * most / (2 * math.pi)
    return ((1 - movement).clamp_min(0) / (1 + turn_cost)).clamp(max=1)


def combine(route, sr, ate, rpe, heading):
    return route * (1 + heading) / 2 * (0.70 + 0.10 * sr + 0.10 / (1 + ate) + 0.10 / (1 + rpe))


def score(pred: Curves, ref: Curves, q: int = 96, parts: bool = False) -> torch.Tensor:
    """Composite score in 0..1 for aligned pairs (pred[i] vs ref[i])."""
    route, sr, ate, rpe = path_terms(pred, ref)
    heading = heading_term(pred, ref, q)
    total = combine(route, sr, ate, rpe, heading)
    if parts:
        return torch.stack([total, sr, ate, rpe, route, heading], 1)
    return total


@torch.no_grad()
def score_matrix(pred: Curves, ref: Curves, pairs: int = 300_000, q: int = 96) -> torch.Tensor:
    """Score of every candidate against every reference: [N_ref, K_pred] float32."""
    k = len(pred)
    out = torch.empty(len(ref), k, dtype=torch.float32, device=ref.xy.device)
    chunk = max(1, pairs // k)
    cols = torch.arange(k, device=ref.xy.device)
    for start in range(0, len(ref), chunk):
        rows = torch.arange(start, min(start + chunk, len(ref)), device=ref.xy.device)
        out[rows] = score(pred.take(cols.repeat(len(rows))), ref.take(rows.repeat_interleave(k)), q).view(len(rows), k).float()
    return out


def _self_check(pairs=4000, seed=0):
    import time

    import numpy as np

    from worldnav import data, metric

    split = data.load('val_seen')
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, len(split.traj_id), pairs), rng.integers(0, len(split.traj_id), pairs)
    b[: pairs // 4] = a[: pairs // 4]                       # identical pairs must score 1
    half = slice(pairs // 4, pairs // 2)                    # near-copies: the regime decisions are made in
    pred_poses, pred_len = split.poses[a].copy(), split.length[a].copy()
    pred_poses[half] = split.poses[b[half]] * rng.uniform(0.8, 1.2, (pairs // 4, 1, 1))
    pred_len[half] = split.length[b[half]]
    exact = metric.score_pairs(pred_poses, pred_len, split.poses[b], split.length[b])
    dev = torch.device('cuda')
    to = lambda x: torch.as_tensor(x, device=dev)
    start = time.time()
    approx = score(Curves(to(pred_poses), to(pred_len)), Curves(to(split.poses[b]), to(split.length[b])), parts=True).double().cpu().numpy()
    took = time.time() - start
    err = approx - exact
    print(f'{pairs} pairs in {took:.2f}s on GPU')
    for i, name in enumerate(metric.COLUMNS):
        print(f'  {name:8s} mean exact {exact[:, i].mean():.4f}  bias {err[:, i].mean():+.5f}  mean|err| {np.abs(err[:, i]).mean():.5f}  max|err| {np.abs(err[:, i]).max():.4f}')
    print(f'  near-copy pairs: score bias {err[half, 0].mean():+.5f}  mean|err| {np.abs(err[half, 0]).mean():.5f}')
    assert np.abs(err[: pairs // 4, 0]).max() < 1e-5 and np.abs(err[:, 0]).mean() < 0.01


if __name__ == '__main__':
    _self_check()
