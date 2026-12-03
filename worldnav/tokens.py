"""Question catalog and renderer of the temporal System-One head.

At every tick the head answers four questions with fixed options:

    stop     is the trajectory finished at this pose?            (yes / no)
    length   how long is the next step?                          (N_LENGTH bins)
    bend     how much does the travel direction change?          (N_BEND bins)
    facing   where does the robot face relative to that travel?  (N_FACING bins)

`render` turns any sequence of answers into poses, so every output is a valid trajectory by
construction. Travel direction and facing are separate questions because recorded headings are
noisy while recorded paths are smooth; a noisy facing answer must not bend the path.

    python -m worldnav.tokens        # range check: score of render(encode(truth)) against truth
"""

from __future__ import annotations

import math

import numpy as np
import torch

N_LENGTH, N_BEND, N_FACING = 128, 129, 129
MAX_STEPS = 64                       # submission limit on actions per episode
MAX_STEP_LENGTH = 2.46               # submission limit on hypot(dx, dy)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def fourier(x: torch.Tensor, octaves: int = 7) -> torch.Tensor:
    """Multi-scale sin/cos code of each value, so a small network can read coordinates precisely."""
    freq = (2.0 ** torch.arange(octaves, device=x.device, dtype=x.dtype)) * (math.pi / 16)
    angle = x[..., None] * freq
    return torch.cat([angle.sin(), angle.cos()], -1).flatten(-2)


def decompose(poses: torch.Tensor, length: torch.Tensor):
    """Local-frame poses [B, T, 3] -> per-step (length, bend, facing) [B, T-1] and a step mask."""
    xy, yaw = poses[..., :2], poses[..., 2]
    move = xy[:, 1:] - xy[:, :-1]
    size = move.norm(dim=-1)
    steps = xy.shape[1] - 1
    mask = torch.arange(steps, device=poses.device)[None] < (length[:, None] - 1)
    direction = torch.atan2(move[..., 1], move[..., 0])
    moving = (size > 1e-6) & mask
    # a step that does not move keeps the previous travel direction (0 before the first move)
    index = torch.where(moving, torch.arange(steps, device=poses.device)[None].expand_as(size), -1).cummax(1).values
    direction = torch.where(index >= 0, direction.gather(1, index.clamp_min(0)), torch.zeros_like(direction))
    before = torch.cat([torch.zeros_like(direction[:, :1]), direction[:, :-1]], 1)
    return size, wrap(direction - before), wrap(yaw[:, 1:] - direction), mask


class Catalog:
    """Fixed options of the length / bend / facing questions.

    Edges are designed (fine where precision matters: short steps, small angles); each option's
    value is the mean of the training steps that fall in it.
    """

    def __init__(self, edges, centers):
        self.edges, self.centers = edges, centers       # three tensors each

    @staticmethod
    def design(device):
        length = torch.cat([torch.tensor([1e-6]), torch.logspace(math.log10(0.004), math.log10(MAX_STEP_LENGTH), N_LENGTH - 1)[:-1]])
        half = math.pi * torch.sinh(torch.linspace(0, 4.0, N_BEND // 2 + 1)[1:]) / math.sinh(4.0)
        shift = half[0] / 2                             # keep 0 inside an option instead of on an edge
        angle = torch.cat([-(half[:-1] - shift).flip(0), half[:-1] - shift])
        return [length.double().to(device), angle.double().to(device), angle.double().to(device)]

    @classmethod
    def fit(cls, poses: torch.Tensor, length: torch.Tensor) -> 'Catalog':
        size, bend, facing, mask = decompose(poses, length)
        edges, centers = cls.design(poses.device), []
        for values, cut in zip((size, bend, facing), edges):
            v = values[mask].double()
            which = torch.bucketize(v, cut)
            mean = torch.zeros(len(cut) + 1, device=v.device, dtype=v.dtype).scatter_add_(0, which, v)
            count = torch.zeros(len(cut) + 1, device=v.device, dtype=v.dtype).scatter_add_(0, which, torch.ones_like(v))
            lo = torch.cat([cut[:1], cut]); hi = torch.cat([cut, cut[-1:]])
            centers.append(torch.where(count > 0, mean / count.clamp_min(1), (lo + hi) / 2))
        return cls(edges, centers)

    def encode(self, poses: torch.Tensor, length: torch.Tensor):
        """-> answers [B, T-1, 3] (long) and the step mask."""
        size, bend, facing, mask = decompose(poses, length)
        answers = torch.stack([torch.bucketize(v.double(), e) for v, e in zip((size, bend, facing), self.edges)], -1)
        return answers, mask

    def render(self, answers: torch.Tensor, steps: torch.Tensor):
        """Answers [B, T, 3] and step counts [B] -> poses [B, T+1, 3] (last pose repeated) and pose counts."""
        size, bend, facing = (c[answers[..., i]] for i, c in enumerate(self.centers))
        mask = torch.arange(answers.shape[1], device=answers.device)[None] < steps[:, None]
        size = (size * mask).clamp(max=MAX_STEP_LENGTH)
        direction = (bend * mask).cumsum(1)
        xy = torch.stack([(size * direction.cos()).cumsum(1), (size * direction.sin()).cumsum(1)], -1)
        yaw = direction + facing
        yaw = torch.cat([torch.zeros_like(yaw[:, :1]), yaw], 1)
        turn = wrap(yaw[:, 1:] - yaw[:, :-1]) * mask          # canonical heading, as the evaluator integrates it
        poses = torch.cat([torch.cat([torch.zeros_like(xy[:, :1]), xy], 1),
                           torch.cat([torch.zeros_like(turn[:, :1]), turn.cumsum(1)], 1)[..., None]], -1)
        return poses, steps + 1

    def state(self):
        return {'edges': [e.cpu() for e in self.edges], 'centers': [c.cpu() for c in self.centers]}

    @classmethod
    def load(cls, state, device):
        return cls([e.to(device) for e in state['edges']], [c.to(device) for c in state['centers']])


def actions(poses: np.ndarray, count: int) -> list:
    """Poses in the initial frame -> the submission's [[dx, dy, dyaw], ...] in the agent's current frame."""
    from worldnav import metric

    return np.round(metric.to_actions(poses[:count, :2].astype(np.float64), poses[:count, 2].astype(np.float64)), 6).tolist()


def _self_check():
    from worldnav import data, metric

    dev = torch.device('cuda')
    known = [data.load(n) for n in ('train', 'val_unseen')]
    cat = Catalog.fit(torch.as_tensor(np.concatenate([k.poses for k in known]), device=dev),
                      torch.as_tensor(np.concatenate([k.length for k in known]), device=dev))
    print('options per question:', [len(c) for c in cat.centers])
    for name in ('val_seen', 'val_unseen'):
        split = data.load(name)
        poses, length = torch.as_tensor(split.poses, device=dev), torch.as_tensor(split.length, device=dev)
        answers, _ = cat.encode(poses, length)
        back, count = cat.render(answers, length - 1)
        rows = metric.score_pairs(back.cpu().numpy(), count.cpu().numpy(), split.poses, split.length)
        # the action round trip is what is actually submitted
        acts = np.array(actions(back[0].cpu().numpy(), int(count[0])))
        xy, yaw = metric.rollout(acts)
        assert np.abs(xy - back[0, :count[0], :2].cpu().numpy()).max() < 1e-4
        print(name, 'range check (render(encode(truth)) vs truth):', {k: round(v, 3) for k, v in metric.summarize(rows).items()})


if __name__ == '__main__':
    _self_check()
