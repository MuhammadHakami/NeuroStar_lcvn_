"""Monocular depth of each picture (frozen Depth Anything V2): how far the free path ahead runs.

One context token per picture: a 16x16 grid of relative inverse depth (disparity over its image
maximum) and its log. The mirrored view is the same grid with its columns flipped.

    python -m worldnav.depth          # cache the grids of every split
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from worldnav import features

DEVICE = torch.device('cuda')
MODEL = 'depth-anything/Depth-Anything-V2-Base-hf'
GRID = 16
SIZE = (322, 518)       # model input (height, width), multiples of 14 with the pictures' 1.6 aspect


@torch.no_grad()
def grids(split_name: str, batch: int = 128) -> torch.Tensor:
    """[pictures, GRID, GRID] mean predicted disparity per cell, cached."""
    path = features.CACHE / f'depth_{split_name}.pt'
    if path.exists():
        return torch.load(path)
    from transformers import AutoModelForDepthEstimation

    model = AutoModelForDepthEstimation.from_pretrained(MODEL, dtype=torch.float16).to(DEVICE).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE)[:, None, None]
    px, out = features.pixels(split_name), []
    for start in range(0, len(px), batch):
        x = F.interpolate(px[start:start + batch].to(DEVICE).float() / 255, size=SIZE, mode='bicubic', align_corners=False)
        d = model(pixel_values=((x - mean) / std).half()).predicted_depth.float()
        out.append(F.adaptive_avg_pool2d(d[:, None], GRID)[:, 0].cpu())
    out = torch.cat(out)
    torch.save(out, path)
    return out


def encode(split_name: str, mirror: bool = False) -> torch.Tensor:
    """[pictures, 1, 2 * GRID * GRID] context token."""
    g = grids(split_name)
    g = (g.flip(-1) if mirror else g).clamp_min(1e-3)
    rel = g / g.flatten(1).amax(1)[:, None, None]
    return torch.cat([rel.flatten(1), rel.log().flatten(1) / 4], 1)[:, None].half()


if __name__ == '__main__':
    for name in ('val_seen', 'val_unseen', 'test', 'train'):
        g = grids(name)
        print(name, tuple(g.shape), f'disparity range {g.min():.2f}..{g.max():.2f}', flush=True)
