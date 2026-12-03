"""Contrastive System-One decision head (verifier), after CLM (Contrastive-LM/CLM): a state embedding and an
action embedding trained with InfoNCE, refined with hard negatives.

  state   the episode's context tokens (image, text, memory, handover), as the temporal head sees them
  action  a whole candidate trajectory
  positive the recorded trajectory; hard negatives: the temporal head's own samples on episodes it never
          trained on (its real mistakes). Targets are graded by each sample's official score.
  video   auxiliary InfoNCE that ties each pose token of the recorded trajectory to the frame seen there.

At decision time the verifier reweights the temporal head's belief samples before the expected-score pick.

    python -m worldnav.verifier --samples mem_v5          # cross-validated check on val_seen
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from worldnav import data, decide, memory, metric, metric_gpu, tokens, train

DEVICE = torch.device('cuda')


class Verifier(nn.Module):
    def __init__(self, context_shape, d=256, heads=8, layers=2, frame_width=1024):
        super().__init__()
        self.project = nn.ModuleList([nn.Sequential(nn.LayerNorm(w), nn.Linear(w, d)) for _, w in context_shape])
        self.kind = nn.Parameter(torch.randn(sum(n for n, _ in context_shape), d) * 0.02)
        layer = lambda: nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True)
        self.state_encoder = nn.TransformerEncoder(layer(), layers)
        self.state_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.pose_in = nn.Linear(3 + 2 + 1 + 3 * 14, d)
        self.position = nn.Parameter(torch.randn(data.MAX_POSES, d) * 0.02)
        self.action_encoder = nn.TransformerEncoder(layer(), layers)
        self.action_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))
        self.frame = nn.Linear(frame_width, d)
        self.pose_to_frame = nn.Linear(d, d)

    def state(self, groups):
        x = torch.cat([p(g.float()) for p, g in zip(self.project, groups)], 1) + self.kind
        return F.normalize(self.state_out(self.state_encoder(x).mean(1)), dim=-1)

    def action(self, poses, count):
        """poses [N, 65, 3], count [N] -> embedding [N, d] and per-pose tokens [N, 65, d]."""
        poses = metric_gpu.pad_last(poses.float(), count)
        travelled = torch.cat([torch.zeros_like(poses[:, :1, 0]), (poses[:, 1:, :2] - poses[:, :-1, :2]).norm(dim=-1).cumsum(1)], 1)
        lengths = torch.stack([poses[..., 0], poses[..., 1], travelled], -1)
        valid = (torch.arange(poses.shape[1], device=poses.device)[None] < count[:, None]).float()
        x = torch.cat([lengths / 4, poses[..., 2:].sin(), poses[..., 2:].cos(), valid[..., None], tokens.fourier(lengths)], -1)
        h = self.action_encoder(self.pose_in(x) + self.position, src_key_padding_mask=valid == 0)
        pooled = (h * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        return F.normalize(self.action_out(pooled), dim=-1), h

    def logits(self, groups, poses, count):
        """groups for B episodes; poses [B, K, 65, 3], count [B, K] -> [B, K]."""
        s = self.state(groups)
        a, _ = self.action(poses.flatten(0, 1), count.flatten())
        return self.scale.exp().clamp(max=100) * (a.view(*count.shape, -1) * s[:, None]).sum(-1)

    def video_loss(self, poses, count, frames):
        """InfoNCE between each true pose token and the frame recorded there (other poses in the batch are negatives)."""
        _, h = self.action(poses, count)
        valid = torch.arange(poses.shape[1], device=poses.device)[None] < count[:, None]
        p = F.normalize(self.pose_to_frame(h[valid]), dim=-1)
        f = F.normalize(self.frame(frames[valid].float()), dim=-1)
        logits = self.scale.exp().clamp(max=100) * p @ f.T
        target = torch.arange(len(p), device=p.device)
        return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def trajectory_frames(split_name):
    """Frame descriptors along each recorded trajectory: [trajectories, 65, D] (zero padded)."""
    d = memory.frame_descriptors(split_name)
    split = data.load(split_name)
    out = torch.zeros(len(split.traj_id), data.MAX_POSES, d['feat'].shape[1], dtype=torch.float16)
    out[d['row'], d['index']] = d['feat']
    return out.to(DEVICE)


def sample_scores(poses, count, truth, truth_count):
    """[E, K] official score (GPU scorer) of every sample against its episode's truth."""
    return decide.against_truth(poses, count, truth, truth_count)


def reweighted_pick(poses, count, weights, headings='smooth'):
    """Expected-score decision where the belief samples are weighted (weights [B, K], rows sum to 1)."""
    batch, n = count.shape
    cand, cand_n = decide.heading_variants(poses, count)
    if headings == 'smooth':
        cand, cand_n = cand[:, 3 * n:], cand_n[:, 3 * n:]
    refs = metric_gpu.Curves(poses.flatten(0, 1), count.flatten())
    alts = metric_gpu.Curves(cand.flatten(0, 1), cand_n.flatten())
    at = torch.arange(n, device=poses.device)
    out = torch.empty(batch, n, device=poses.device)
    for start in range(0, batch, 48):
        base = torch.arange(start, min(start + 48, batch), device=poses.device)[:, None, None]
        pred = (base * n + at[None, :, None]).expand(-1, n, n).flatten()
        ref = (base * n + at[None, None, :]).expand(-1, n, n).flatten()
        score = metric_gpu.score(alts.take(pred), refs.take(ref)).view(-1, n, n).float()
        out[start:start + 48] = (score * weights[start:start + 48, None, :]).sum(2)
    best = out.argmax(1)
    rows = torch.arange(batch, device=poses.device)
    return cand[rows, best], cand_n[rows, best]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--samples', default='mem_v5', help='dev run whose held-out val_seen samples are the hard negatives')
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--negatives', type=int, default=16)
    p.add_argument('--video', type=float, default=0.1)
    p.add_argument('--fold', type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(0)
    _, _, _, held, _, _ = train.build('dev', 0, 0)
    context, truth, truth_n, split, episodes = held['seen']
    samples, sample_n = torch.load(data.ROOT / 'runs' / args.samples / 'samples_val_seen_64.pt')
    samples, sample_n = samples.to(DEVICE), sample_n.to(DEVICE)
    start = time.time()
    scores = torch.cat([sample_scores(samples[s:s + 512], sample_n[s:s + 512], truth[s:s + 512], truth_n[s:s + 512])
                        for s in range(0, len(samples), 512)])
    print(f'scored {scores.numel()} samples in {time.time() - start:.0f}s; mean sample score {100 * scores.mean():.1f}, best-of-64 {100 * scores.max(1).values.mean():.1f}', flush=True)
    frames = trajectory_frames('val_seen')[torch.as_tensor(split.traj_index, device=DEVICE)]
    fold = torch.as_tensor(data.folds(split, 5)[split.traj_index], device=DEVICE)
    fit, check = (fold != args.fold).nonzero().squeeze(1), (fold == args.fold).nonzero().squeeze(1)
    model = Verifier(context.shape).to(DEVICE)
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(optim, 3e-4, total_steps=args.steps, pct_start=0.05)
    for step in range(1, args.steps + 1):
        rows = fit[torch.randint(len(fit), (args.batch,), device=DEVICE)]
        pick = torch.randint(64, (args.batch, args.negatives), device=DEVICE)
        poses = torch.cat([truth[rows, None], samples[rows[:, None], pick]], 1)
        count = torch.cat([truth_n[rows, None], sample_n[rows[:, None], pick]], 1)
        graded = torch.cat([torch.ones(args.batch, 1, device=DEVICE), scores[rows[:, None], pick]], 1)
        target = F.softmax(graded / 0.05, -1)                             # graded hard negatives
        logits = model.logits(context.batch(rows), poses, count)
        loss = -(target * F.log_softmax(logits, -1)).sum(-1).mean()
        if args.video:
            loss = loss + args.video * model.video_loss(truth[rows[:32]], truth_n[rows[:32]], frames[rows[:32]])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        sched.step()
        if step % 500 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                w = torch.cat([F.softmax(model.logits(context.batch(check[s:s + 256]), samples[check[s:s + 256]], sample_n[check[s:s + 256]]), -1)
                               for s in range(0, len(check), 256)])
                top1 = scores[check].gather(1, w.argmax(1, keepdim=True)).mean()
                print(f'step {step} {time.time() - start:.0f}s loss {loss.item():.3f} | held-out fold: verifier top-1 sample score {100 * top1:.2f} '
                      f'(random sample {100 * scores[check].mean():.2f}, best {100 * scores[check].max(1).values.mean():.2f})', flush=True)
            model.train()
    # decision on the held-out fold, exact metric
    model.eval()
    ti = split.traj_index[episodes.cpu().numpy()][check.cpu().numpy()]
    with torch.no_grad():
        logits = torch.cat([model.logits(context.batch(check[s:s + 256]), samples[check[s:s + 256]], sample_n[check[s:s + 256]])
                            for s in range(0, len(check), 256)])
    for name, temp, mix in (('plain expected-score pick', 1.0, 0.0), ('verifier-weighted, mix 0.5', 1.0, 0.5),
                            ('verifier-weighted, mix 1.0', 1.0, 1.0), ('verifier-weighted, T=2, mix 1.0', 2.0, 1.0)):
        w = mix * F.softmax(logits / temp, -1) + (1 - mix) / 64
        chosen, chosen_n = [], []
        for s in range(0, len(check), 256):
            c, n = reweighted_pick(samples[check[s:s + 256]], sample_n[check[s:s + 256]], w[s:s + 256])
            chosen.append(c); chosen_n.append(n)
        rows = metric.score_pairs(torch.cat(chosen).double().cpu().numpy(), torch.cat(chosen_n).cpu().numpy(),
                                  split.poses[ti], split.length[ti])
        print(f'  {name:34s} exact score {100 * rows[:, 0].mean():.2f}', flush=True)
    torch.save({'model': model.state_dict(), 'context_shape': context.shape}, data.ROOT / 'runs' / f'verifier_{args.samples}.pt')


if __name__ == '__main__':
    main()
