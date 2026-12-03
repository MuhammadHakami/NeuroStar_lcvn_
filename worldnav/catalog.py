"""The option catalog of the System-One head: K candidate trajectories and their score tables.

A System-One head can only answer with an option that is in its catalog, so the catalog bounds
the reachable score ("range"). `coverage` reports that bound.
"""

from __future__ import annotations

import numpy as np
import torch

from worldnav import data, metric_gpu

DEVICE = torch.device('cuda')


def curves(poses: np.ndarray, length: np.ndarray) -> metric_gpu.Curves:
    return metric_gpu.Curves(torch.as_tensor(poses, device=DEVICE), torch.as_tensor(length, device=DEVICE))


def sample_anchors(split: data.Split, k: int, seed: int = 0) -> np.ndarray:
    """Rows of `split` used as options: a random draw with equal share per data source."""
    rng = np.random.default_rng(seed)
    sources = np.unique(split.source)
    picks = [rng.choice(np.flatnonzero(split.source == s), k // len(sources), replace=False) for s in sources]
    return np.sort(np.concatenate(picks))


def greedy_cover(table: torch.Tensor, k: int, start: int | None = None) -> torch.Tensor:
    """Pick k columns of a [N, C] score table that maximise the mean over rows of the best picked score."""
    best = torch.zeros(table.shape[0], device=table.device)
    chosen = []
    for _ in range(k):
        gain = (table - best[:, None]).clamp_min(0).sum(0)
        pick = int(gain.argmax()) if start is None or chosen else start
        chosen.append(pick)
        best = torch.maximum(best, table[:, pick])
    return torch.tensor(chosen, device=table.device)


def score_table(options: metric_gpu.Curves, split: data.Split) -> torch.Tensor:
    """[trajectories of split, K] approximate official score of every option on every trajectory."""
    return metric_gpu.score_matrix(options, curves(split.poses, split.length))
