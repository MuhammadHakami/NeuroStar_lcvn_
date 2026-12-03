"""Every recorded frame as a training start.

A trajectory of n poses gives n-1 further training examples: the picture at pose j with the rest
of the trajectory (poses j..n-1, expressed in the frame of pose j) as the target, under the same
instruction. The instruction's opening may already be behind the robot, so these examples are
marked as "midway" to the head; their value is teaching the backbone what a path looks like from
a picture with ~17x more pictures (26k TartanDrive pictures instead of 1.5k).

    python -m worldnav.frames train val_unseen val_seen      # build the pixel stores
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from worldnav import data, features, memory, tokens

DEVICE = torch.device('cuda')
STORE = Path.home() / '.cache/worldnav'          # ~85 GB of raw pixels; kept off the project volume
SHAPE = (3, features.HEIGHT, features.WIDTH)
MIN_STEPS = 3                                    # a midway example must have at least this many steps left


def pixel_store(split_name: str) -> np.memmap:
    """uint8 [frames, 3, H, W] of every frame of a split, in `memory.frame_list` order (built once)."""
    paths = memory.frame_list(data.load(split_name))[0]
    path = STORE / f'frames_{split_name}.u8'
    if path.exists() and path.stat().st_size == len(paths) * int(np.prod(SHAPE)):
        return np.memmap(path, np.uint8, 'r', shape=(len(paths), *SHAPE))
    from PIL import Image

    STORE.mkdir(parents=True, exist_ok=True)
    out = np.memmap(str(path) + '.tmp', np.uint8, 'w+', shape=(len(paths), *SHAPE))

    def read(i):
        picture = Image.open(paths[i]).convert('RGB').resize((features.WIDTH, features.HEIGHT), Image.BICUBIC)
        out[i] = np.asarray(picture).transpose(2, 0, 1)

    with ThreadPoolExecutor(24) as pool:
        list(pool.map(read, range(len(paths)), chunksize=512))
    out.flush()
    Path(str(path) + '.tmp').rename(path)
    return np.memmap(path, np.uint8, 'r', shape=(len(paths), *SHAPE))


def local_from(world: torch.Tensor, length: torch.Tensor, start: torch.Tensor):
    """Recorded poses [B, T, 3] seen from pose `start` [B] -> local poses [B, T, 3] (last pose repeated), counts."""
    steps = world.shape[1]
    index = (start[:, None] + torch.arange(steps, device=world.device)[None]).minimum(length[:, None] - 1)
    rest = world.gather(1, index[..., None].expand(-1, -1, 3))
    origin = rest[:, :1]
    d = rest[..., :2] - origin[..., :2]
    c, s = origin[..., 2].cos(), origin[..., 2].sin()
    turn = tokens.wrap(rest[:, 1:, 2] - rest[:, :-1, 2])
    yaw = torch.cat([torch.zeros_like(turn[:, :1]), turn.cumsum(1)], 1)
    return torch.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], yaw], -1), length - start


class Midway:
    """Sampler of midway training examples over the frames of a memory bank."""

    def __init__(self, bank: memory.Bank, members, prompts, catalog, k: int, tartan_repeat: int = 1, mirror: bool = False):
        """members: [(split name, rows or None)] as given to the bank; prompts: {split: (ids, mask)} per mirror flag."""
        self.bank, self.catalog, self.prompts = bank, catalog, prompts
        self.stores, member, position, self.episodes = [], [], [], []
        for m, (name, rows) in enumerate(members):
            split, d = data.load(name), memory.frame_descriptors(name)
            keep = bank.segment_of[name][d['row'].numpy()] >= 0
            member.append(np.full(int(keep.sum()), m)); position.append(np.flatnonzero(keep))
            self.stores.append(pixel_store(name))
            order = np.argsort(split.traj_index, kind='stable').reshape(-1, 3)             # the three episodes of each trajectory
            rows = np.arange(len(split.traj_id)) if rows is None else np.asarray(rows)
            self.episodes.append(torch.as_tensor(order[rows], device=DEVICE))
        self.member, self.position = np.concatenate(member), np.concatenate(position)
        self.names = [name for name, _ in members]
        first = np.cumsum([0] + [len(e) for e in self.episodes])[:-1]
        self.first_segment = torch.as_tensor(first, device=DEVICE)
        ok = (bank.index >= 1) & (bank.length[bank.seg] - 1 - bank.index >= MIN_STEPS)
        weight = ok.float() * torch.where(bank.source[bank.seg] == data.SOURCES.index('tartan'), float(tartan_repeat), 1.0)
        self.member_of_frame = torch.as_tensor(self.member, device=DEVICE)
        self.weight = [weight * (self.member_of_frame == m) for m in range(len(members))]      # per split, so a batch reads one store
        self.share = torch.stack([w.sum() for w in self.weight])
        self.count = int(ok.sum())
        # memory tokens of every frame, with its own trajectory removed from the bank
        self.memory = {False: self._tokens(k, False)}
        if mirror:
            self.memory[True] = self._tokens(k, True)

    def _tokens(self, k, mirror):
        out = [self.bank.tokens(self.bank.feat[s:s + 8192], self.bank.seg[s:s + 8192], k, mirror) for s in range(0, len(self.bank.feat), 8192)]
        return torch.cat(out)

    def batch(self, size: int, mirror: bool = False):
        """-> raw context groups [pictures, prompt ids, mask, memory tokens], answers, step counts."""
        m = int(torch.multinomial(self.share, 1))
        frame = torch.multinomial(self.weight[m], size, replacement=True).sort().values          # sorted: sequential disk reads
        seg, start = self.bank.seg[frame], self.bank.index[frame]
        where = self.position[frame.cpu().numpy()]
        pixels = torch.from_numpy(np.ascontiguousarray(self.stores[m][where])).to(DEVICE)
        episode = self.episodes[m][seg - self.first_segment[m], torch.randint(0, 3, (len(seg),), device=DEVICE)]
        ids, mask = self.prompts[mirror][self.names[m]]
        poses, count = local_from(self.bank.world[seg], self.bank.length[seg], start)
        if mirror:
            pixels, poses = pixels.flip(-1), poses * torch.tensor([1.0, -1.0, -1.0], device=DEVICE, dtype=poses.dtype)
        answers, _ = self.catalog.encode(poses, count)
        return [pixels, ids[episode], mask[episode], self.memory[mirror][frame]], answers, count - 1


if __name__ == '__main__':
    for split_name in sys.argv[1:]:
        store = pixel_store(split_name)
        print(split_name, store.shape, flush=True)


# ------------------------------------------------- midway examples on cached (frozen) image features
EVERY = 3            # in-domain frames kept (one in EVERY); TartanDrive keeps all of its few frames


@torch.no_grad()
def frame_features(split_name: str, positions: np.ndarray, tag: str) -> list:
    """Cached encoder outputs for chosen frames of a split, in `inputs.load` image-group order.

    -> [grid, cls] per image encoder, each [len(positions), tokens, width] float16 (CPU).
    """
    from transformers import AutoModel

    from worldnav import inputs

    path = features.CACHE / f'framefeat_{split_name}_{tag}.pt'
    if path.exists():
        return torch.load(path)
    store, out = pixel_store(split_name), []
    for name in inputs.IMAGE:
        model = AutoModel.from_pretrained(name, dtype=torch.float16)
        model = getattr(model, 'vision_model', model).to(DEVICE).eval()
        siglip = 'siglip' in name.lower()
        mean = torch.tensor([0.5] * 3 if siglip else [0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
        std = torch.tensor([0.5] * 3 if siglip else [0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
        grid, cls = [], []
        for start in range(0, len(positions), 512):
            x = torch.from_numpy(np.ascontiguousarray(store[positions[start:start + 512]])).to(DEVICE).float() / 255
            x = torch.nn.functional.interpolate(x, size=(224, 224), mode='bilinear', antialias=True, align_corners=False)
            result = model(pixel_values=((x - mean) / std).half())
            hidden = result.last_hidden_state
            side = int(hidden.shape[1] ** 0.5)
            patches = hidden[:, hidden.shape[1] - side * side:]
            pooled = torch.nn.functional.adaptive_avg_pool2d(patches.transpose(1, 2).reshape(len(x), -1, side, side).float(), 4)
            grid.append(pooled.flatten(2).transpose(1, 2).half().cpu())
            cls.append((result.pooler_output if siglip else hidden[:, 0])[:, None].half().cpu())
        out += [torch.cat(grid), torch.cat(cls)]
        del model
    torch.save(out, path)
    return out


class MidwayCached:
    """Midway examples for the cached-feature head: same idea as `Midway`, frozen image features."""

    def __init__(self, bank: memory.Bank, members, text_groups, catalog, k: int, tartan_repeat: int = 1, tag: str = 'dev', hand: bool = False):
        """text_groups: {split: [tensors per episode]} (the text groups of `inputs.load`)."""
        self.bank, self.catalog, self.text = bank, catalog, text_groups
        ok = (bank.index >= 1) & (bank.length[bank.seg] - 1 - bank.index >= MIN_STEPS)
        tartan = bank.source[bank.seg] == data.SOURCES.index('tartan')
        ok &= tartan | (bank.index % EVERY == 1)
        self.frames = ok.nonzero().squeeze(1)                                    # bank frames that have features
        self.weight = torch.where(tartan[self.frames], float(tartan_repeat), 1.0)
        member, position, self.episodes, self.names, feats = [], [], [], [], None
        for m, (name, rows) in enumerate(members):
            split, d = data.load(name), memory.frame_descriptors(name)
            keep = bank.segment_of[name][d['row'].numpy()] >= 0
            member.append(np.full(int(keep.sum()), m)); position.append(np.flatnonzero(keep))
            order = np.argsort(split.traj_index, kind='stable').reshape(-1, 3)
            rows = np.arange(len(split.traj_id)) if rows is None else np.asarray(rows)
            self.episodes.append(torch.as_tensor(order[rows], device=DEVICE))
            self.names.append(name)
        member, position = np.concatenate(member), np.concatenate(position)
        chosen = self.frames.cpu().numpy()
        parts = []
        for m, (name, _) in enumerate(members):
            mine = member[chosen] == m
            parts.append((mine, frame_features(name, position[chosen][mine], tag)))
        self.image = []
        for g in range(len(parts[0][1])):
            full = torch.empty(len(chosen), *parts[0][1][g].shape[1:], dtype=torch.float16)
            for mine, feats in parts:
                full[torch.from_numpy(mine)] = feats[g]
            self.image.append(full.to(DEVICE))
        self.member = torch.as_tensor(member[chosen], device=DEVICE)
        first = np.cumsum([0] + [len(e) for e in self.episodes])[:-1]
        self.first_segment = torch.as_tensor(first, device=DEVICE)
        self.memory = torch.cat([bank.tokens(bank.feat[self.frames[s:s + 8192]], bank.seg[self.frames[s:s + 8192]], k)
                                 for s in range(0, len(self.frames), 8192)])
        self.count = len(self.frames)
        # a start in mid-video has no released predecessor, so its handover token says 'nothing known'
        self.hand = torch.zeros_like(memory.handover(bank, bank.feat[self.frames[:1]], bank.seg[self.frames[:1]])[0]) if hand else None

    def batch(self, size: int):
        """-> context groups in `inputs.load` order plus memory tokens, answers, step counts."""
        pick = torch.multinomial(self.weight, size, replacement=True)
        frame, m = self.frames[pick], self.member[pick]
        seg, start = self.bank.seg[frame], self.bank.index[frame]
        style = torch.randint(0, 3, (size,), device=DEVICE)
        text = None
        for k in range(len(self.names)):                                         # text rows live in per-split tables
            rows = (m == k).nonzero().squeeze(1)
            if len(rows) == 0:
                continue
            episode = self.episodes[k][seg[rows] - self.first_segment[k], style[rows]]
            part = [g[episode] for g in self.text[self.names[k]]]
            if text is None:
                text = [torch.empty(size, *p.shape[1:], dtype=p.dtype, device=DEVICE) for p in part]
            for t, p in zip(text, part):
                t[rows] = p
        poses, count = local_from(self.bank.world[seg], self.bank.length[seg], start)
        answers, _ = self.catalog.encode(poses, count)
        extra = [self.hand.expand(size, -1, -1)] if self.hand is not None else []
        return [g[pick] for g in self.image] + text + [self.memory[pick]] + extra, answers, count - 1
