"""Backbone outputs of an episode, as groups of context tokens held on the GPU.

A group is a tensor [rows, tokens, width] plus how an episode finds its row: image groups are
stored once per trajectory picture, text groups once per instruction.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from worldnav import data, features

DEVICE = torch.device('cuda')
IMAGE = ('facebook/dinov2-large', 'google/siglip2-so400m-patch14-224')
TEXT = ('Qwen/Qwen3-Embedding-0.6B', 'BAAI/bge-large-en-v1.5', 'Alibaba-NLP/gte-modernbert-base')


@dataclass
class Context:
    groups: list              # tensors [rows, tokens, width] (float16, on GPU)
    per_image: list           # bool per group: indexed by picture (True) or by episode (False)
    picture: torch.Tensor     # [episodes] row of each episode's picture

    def __len__(self):
        return len(self.picture)

    def batch(self, episodes: torch.Tensor) -> list:
        return [g[self.picture[episodes] if shared else episodes] for g, shared in zip(self.groups, self.per_image)]

    @property
    def shape(self):
        return [(g.shape[1], g.shape[2]) for g in self.groups]


def picture_rows(split_name: str) -> torch.Tensor:
    if split_name == 'test':               # test pictures are stored once per episode
        return torch.arange(len(features.test_episodes()[0]), device=DEVICE)
    return torch.as_tensor(data.load(split_name).traj_index, device=DEVICE)


def load(split_name: str, grid: int = 4, mirror: bool = False) -> Context:
    groups, per_image = [], []
    for name in IMAGE:
        f = features.encode_image(name, split_name, grid=grid, mirror=mirror)
        groups += [f['grid'].to(DEVICE), f['cls'][:, None].to(DEVICE)]
        per_image += [True, True]
    for name in TEXT:
        f = features.encode_text(name, split_name, mirror=mirror)
        groups += [f['mean'][:, None].to(DEVICE), f['cls' if 'Qwen' not in name else 'last'][:, None].to(DEVICE)]
        per_image += [False, False]
    return Context(groups, per_image, picture_rows(split_name))


def join(parts: list, episodes: list) -> Context:
    """Concatenate the chosen episodes of several splits into one Context."""
    groups, picture, offset = [], [], 0
    for i, shared in enumerate(parts[0].per_image):
        pieces = [p.groups[i] if shared else p.groups[i][e] for p, e in zip(parts, episodes)]
        if pieces[0].dim() == 2:           # padded prompt ids / masks: splits differ in padded length
            widest = max(x.shape[1] for x in pieces)
            pieces = [torch.nn.functional.pad(x, (0, widest - x.shape[1])) for x in pieces]
        groups.append(torch.cat(pieces))
    for p, e in zip(parts, episodes):
        picture.append(p.picture[e] + offset)
        offset += p.groups[0].shape[0]
    return Context(groups, parts[0].per_image, torch.cat(picture))
