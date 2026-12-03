"""Long-term memory: the recordings the model has been trained on, searchable by what a place looks like.

Every frame of every known trajectory is stored with a visual descriptor and its recorded pose.
A query picture retrieves the frames that look most alike; each retrieved frame becomes one
memory token describing, in that frame's own coordinates, how its recording continues.
The head is trained with the query's own trajectory removed from the bank, so it has to learn
what retrieved neighbours do and do not tell it.

    python -m worldnav.memory frames train val_seen val_unseen     # build frame descriptors
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from worldnav import data, features
from worldnav.tokens import fourier

DEVICE = torch.device('cuda')
DESCRIPTOR = 'facebook/dinov2-large'


def frame_list(split: data.Split):
    """-> (paths, trajectory row, frame index) for every recorded frame of a split."""
    paths, row, index = [], [], []
    for r, first in enumerate(split.image):
        folder, name = Path(first).parent, Path(first).name
        pad = len(Path(name).stem)                       # '0.jpg' or '0000.jpg'
        for i in range(int(split.length[r])):
            paths.append(str(folder / f'{i:0{pad}d}.jpg'))
            row.append(r)
            index.append(i)
    return paths, np.array(row), np.array(index)


@torch.no_grad()
def frame_descriptors(split_name: str, batch: int = 1024):
    """Unit-norm descriptor of every frame: {'feat' [F, D] float16, 'row' [F], 'index' [F]}, cached."""
    path = features.CACHE / f'frames_{split_name}.pt'
    if path.exists():
        return torch.load(path)
    from PIL import Image
    from transformers import AutoModel

    split = data.load(split_name)
    paths, row, index = frame_list(split)
    model = AutoModel.from_pretrained(DESCRIPTOR, dtype=torch.float16).to(DEVICE).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    def read(p):
        return np.asarray(Image.open(p).convert('RGB').resize((features.WIDTH, features.HEIGHT), Image.BICUBIC))

    feat = torch.empty(len(paths), model.config.hidden_size, dtype=torch.float16)
    with ThreadPoolExecutor(24) as pool:
        for start in range(0, len(paths), batch):
            x = torch.from_numpy(np.stack(list(pool.map(read, paths[start:start + batch])))).to(DEVICE).permute(0, 3, 1, 2).float() / 255
            x = torch.nn.functional.interpolate(x, size=(224, 224), mode='bilinear', antialias=True, align_corners=False)
            cls = model(pixel_values=((x - mean) / std).half()).last_hidden_state[:, 0].float()
            feat[start:start + len(x)] = torch.nn.functional.normalize(cls, dim=-1).half().cpu()
            if start % (batch * 50) == 0:
                print(f'  {split_name} frames {start}/{len(paths)}', flush=True)
    out = {'feat': feat, 'row': torch.from_numpy(row), 'index': torch.from_numpy(index)}
    torch.save(out, path)
    return out


if __name__ == '__main__':
    if sys.argv[1] == 'frames':
        for name in sys.argv[2:]:
            d = frame_descriptors(name)
            print(name, tuple(d['feat'].shape), flush=True)


# ------------------------------------------------------------------ the bank
def order_key(traj_id: str, source: int):
    """(recording, segment index): consecutive indices of a recording are consecutive in time."""
    if source == data.SOURCES.index('tartan'):
        rec, i = traj_id.rsplit('_', 1)
    else:
        rec, i, _ = traj_id.rsplit('_', 2)
    return rec, int(i)


def query_descriptors(split_name: str) -> torch.Tensor:
    """Descriptor of each picture of a split (its initial frame), [pictures, D] on the GPU."""
    if split_name != 'test':
        d = frame_descriptors(split_name)
        return d['feat'][d['index'] == 0].to(DEVICE)
    path = features.CACHE / 'frames_test_first.pt'
    if not path.exists():
        cls = features.encode_image(DESCRIPTOR, 'test')['cls'].float()
        torch.save(torch.nn.functional.normalize(cls, dim=-1).half(), path)
    return torch.load(path).to(DEVICE)


class Bank:
    """Frames and recorded poses of the trajectories the model is allowed to remember."""

    def __init__(self, members):
        """members: [(split name, trajectory rows to include or None for all)]"""
        world, length, source, recording, feat, seg, index, self.segment_of = [], [], [], [], [], [], [], {}
        order = []
        offset = 0
        for name, rows in members:
            split, d = data.load(name), frame_descriptors(name)
            both = torch.cat([d['feat'], frame_thumbs(name)], 1)          # semantic + pixel-level; a dot product adds the two
            rows = np.arange(len(split.traj_id)) if rows is None else np.asarray(rows)
            lookup = np.full(len(split.traj_id), -1)
            lookup[rows] = offset + np.arange(len(rows))
            keep = lookup[d['row'].numpy()] >= 0
            feat.append(both[keep]); seg.append(torch.from_numpy(lookup[d['row'].numpy()][keep])); index.append(d['index'][keep])
            world.append(split.world[rows]); length.append(split.length[rows]); source.append(split.source[rows])
            recording += [split.recording[r] for r in rows]
            order += [order_key(split.traj_id[r], split.source[r]) for r in rows]
            self.segment_of[name] = lookup
            offset += len(rows)
        self.world = torch.as_tensor(np.concatenate(world), device=DEVICE)
        self.length = torch.as_tensor(np.concatenate(length), device=DEVICE)
        self.source = torch.as_tensor(np.concatenate(source), device=DEVICE)
        self.feat, self.seg, self.index = torch.cat(feat).to(DEVICE), torch.cat(seg).to(DEVICE), torch.cat(index).to(DEVICE)
        self.following, self.gap = self._successors(order)

    def _successors(self, order):
        """[S, 2] the next two segments of the same recording in time order (-1: none), and their index gaps."""
        out, gap = np.full((len(order), 2), -1), np.zeros((len(order), 2))
        groups = {}
        for s, (rec, i) in enumerate(order):
            groups.setdefault(rec, []).append((i, s))
        for members in groups.values():
            members.sort()
            for k, (i, s) in enumerate(members):
                for j in range(2):
                    if k + 1 + j < len(members):
                        out[s, j], gap[s, j] = members[k + 1 + j][1], members[k + 1 + j][0] - i
        return torch.as_tensor(out, device=DEVICE), torch.as_tensor(gap, device=DEVICE)

    def _following(self, recording):
        """[S, 2] the two segments of the same recording that start nearest to where each segment ends (-1: none)."""
        world, length = self.world.cpu().numpy(), self.length.cpu().numpy()
        start, end = world[:, 0, :2], world[np.arange(len(world)), length - 1, :2]
        groups = {}
        for s, name in enumerate(recording):
            groups.setdefault(name, []).append(s)
        out = np.full((len(world), 2), -1)
        for members in groups.values():
            members = np.array(members)
            if len(members) < 2:
                continue
            gap = np.linalg.norm(end[members][:, None] - start[members][None], axis=-1)
            np.fill_diagonal(gap, np.inf)
            order = np.argsort(gap, 1)[:, :2]
            out[members, :order.shape[1]] = members[order]
            out[members[np.isinf(np.take_along_axis(gap, order, 1))[:, -1]], order.shape[1] - 1] = -1
        return torch.as_tensor(out, device=DEVICE)

    @torch.no_grad()
    def retrieve(self, query, exclude, k=8, pool=64):
        """Best-matching frame of each of the k most similar segments: (segment, frame index, similarity) [Q, k]."""
        segs, idxs, sims = [], [], []
        for start in range(0, len(query), 512):
            q = query[start:start + 512]
            sim = q @ self.feat.T
            sim = sim.masked_fill(self.seg[None] == exclude[start:start + 512, None], -1)
            top, at = sim.float().topk(pool, dim=1)
            seg = self.seg[at]
            repeat = (seg[:, :, None] == seg[:, None, :]).tril(-1).any(-1)          # a better frame of that segment came earlier
            order = (repeat.float() * pool + torch.arange(pool, device=DEVICE)).argsort(1)[:, :k]
            segs.append(seg.gather(1, order)); idxs.append(self.index[at].gather(1, order)); sims.append(top.gather(1, order))
        return torch.cat(segs), torch.cat(idxs), torch.cat(sims)

    @torch.no_grad()
    def retrieve_predecessor(self, query, exclude, k=4, pool=64):
        """The query picture is the first frame of a segment missing from the bank, so its predecessor is the
        last frame of a bank segment whose next bank segment (the query's own one never counts) is >= 2 indices away.
        -> (segment, frame index, similarity) [Q, k] restricted to such frames."""
        if not hasattr(self, 'last_frames'):
            self.last_frames = (self.index == self.length[self.seg] - 1).nonzero().squeeze(1)
        feat, seg_all = self.feat[self.last_frames], self.seg[self.last_frames]
        segs, idxs, sims = [], [], []
        for start in range(0, len(query), 512):
            ex = exclude[start:start + 512]
            sim = (query[start:start + 512] @ feat.T).float().masked_fill(seg_all[None] == ex[:, None], -9)
            top, at = sim.topk(pool, dim=1)
            seg = seg_all[at]
            first, gap = self.following[seg], self.gap[seg]
            skip = first[..., 0] == ex[:, None]
            nxt = torch.where(skip, first[..., 1], first[..., 0])
            eff = torch.where(nxt >= 0, torch.where(skip, gap[..., 1], gap[..., 0]), torch.full_like(gap[..., 0], 99.0))
            score = torch.where(eff >= 2, top, top - 10)                    # allowed predecessors first, order kept
            order = score.argsort(1, descending=True)[:, :k]
            segs.append(seg.gather(1, order)); idxs.append(self.length[seg.gather(1, order)] - 1); sims.append(top.gather(1, order))
        return torch.cat(segs), torch.cat(idxs), torch.cat(sims)

    @torch.no_grad()
    def tokens(self, query, exclude, k=8, mirror=False, predecessors=4):
        """Memory tokens [Q, k + predecessors, F]: how each retrieved frame's recording continues, in that frame's coordinates."""
        seg, idx, sim = self.retrieve(query, exclude, k)
        if predecessors:
            ps, pi, psim = self.retrieve_predecessor(query, exclude, predecessors)
            seg, idx, sim = torch.cat([seg, ps], 1), torch.cat([idx, pi], 1), torch.cat([sim, psim], 1)
        kind_of = torch.cat([torch.zeros(k), torch.ones(predecessors)]).to(DEVICE).expand(len(seg), -1)
        world, n = self.world[seg], self.length[seg]                                # [Q, k, 65, 3], [Q, k]
        take = lambda i: world.gather(2, i.clamp(0, 64)[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
        here, last = take(idx), take(n - 1)
        ahead, behind = take((idx + 1).minimum(n - 1)), take((idx - 1).clamp_min(0))
        motion = torch.where(((idx + 1) < n)[..., None], ahead - here, here - behind)[..., :2]
        travel = torch.atan2(motion[..., 1], motion[..., 0])
        first = self.following[seg]                                                 # [Q, k, 2]
        skip = first[..., 0] == exclude[:, None]                                  # the query's own segment is never shown
        nxt = torch.where(skip, first[..., 1], first[..., 0])
        gap = torch.where(skip, self.gap[seg][..., 1], self.gap[seg][..., 0]) * (nxt >= 0)
        known = nxt >= 0
        nxt_world, nxt_n = self.world[nxt.clamp_min(0)], self.length[nxt.clamp_min(0)]
        nxt_start = nxt_world[:, :, 0]
        nxt_end = nxt_world.gather(2, (nxt_n - 1)[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)

        def seen_from(point, angle):
            d = point[..., :2] - here[..., :2]
            c, s = angle.cos(), angle.sin()
            return torch.stack([c * d[..., 0] + s * d[..., 1], flip * (-s * d[..., 0] + c * d[..., 1])], -1)

        flip = -1.0 if mirror else 1.0            # the same memory seen in the left-right mirrored world
        coords, angles = [], []
        for point, valid in ((last, torch.ones_like(known)), (nxt_start, known), (nxt_end, known)):
            for frame in (here[..., 2], travel):
                coords.append(seen_from(point, frame) * valid[..., None])
            coords.append(((point[..., :2] - here[..., :2]).norm(dim=-1) * valid)[..., None])
            turn = point[..., 2] - here[..., 2]
            angles += [flip * turn.sin() * valid, turn.cos() * valid]
        steps = (world[:, :, 1:, :2] - world[:, :, :-1, :2]).norm(dim=-1)                 # padded steps are zero
        typical = steps.sum(-1) / (n - 1)
        window = (torch.arange(64, device=DEVICE)[None, None] < idx[..., None]) & (torch.arange(64, device=DEVICE)[None, None] >= idx[..., None] - 3)
        recent = torch.where(idx > 0, (steps * window).sum(-1) / window.sum(-1).clamp_min(1), typical)
        gap = (nxt_start[..., :2] - last[..., :2]).norm(dim=-1) * known
        lengths = torch.cat(coords + [typical[..., None], recent[..., None], gap[..., None]], -1)   # all in map units
        offset = here[..., 2] - travel
        nxt_steps = (nxt_world[:, :, 1:4, :2] - nxt_world[:, :, :3, :2]).norm(dim=-1).mean(-1) * known
        lengths = torch.cat([lengths, nxt_steps[..., None]], -1)
        plain = torch.stack([sim.double(), idx / 20, (n - 1 - idx) / 20, n / 20, known.double(), flip * offset.sin(), offset.cos(),
                             gap / 4, (gap == 1).double(), (gap == 2).double(), (gap == 3).double(),
                             ((idx == n - 1) & (gap == 2)).double(), kind_of.double()] + angles, -1)
        kind = torch.nn.functional.one_hot(self.source[seg], len(data.SOURCES)).double()
        return torch.cat([plain, kind, lengths / 4, fourier(lengths)], -1).half()


def group(bank: Bank, split_name: str, k: int = 8, mirror: bool = False) -> torch.Tensor:
    """Memory tokens of every picture of a split; pictures that are in the bank do not retrieve themselves."""
    query = torch.cat([query_descriptors(split_name), query_thumbs(split_name)], 1)
    own = bank.segment_of.get(split_name)
    exclude = torch.as_tensor(own, device=DEVICE) if own is not None else torch.full((len(query),), -1, device=DEVICE)
    return bank.tokens(query, exclude, k, mirror)


THUMB = (32, 20)      # width, height of the pixel-level descriptor


def _standardize(x: torch.Tensor) -> torch.Tensor:
    x = x.flatten(1).float()
    return torch.nn.functional.normalize(x - x.mean(1, keepdim=True), dim=-1)


def frame_thumbs(split_name: str) -> torch.Tensor:
    """Zero-mean unit-norm low-resolution copy of every frame (same order as `frame_descriptors`), cached.

    Consecutive frames of a recording are almost identical pixel-wise, which this captures and a
    semantic descriptor does not.
    """
    path = features.CACHE / f'thumbs_{split_name}.pt'
    if path.exists():
        return torch.load(path)
    from PIL import Image

    paths = frame_list(data.load(split_name))[0]

    def read(p):
        picture = Image.open(p).convert('RGB').resize((features.WIDTH, features.HEIGHT), Image.BICUBIC)
        return np.asarray(picture.resize(THUMB, Image.BOX))

    with ThreadPoolExecutor(24) as pool:
        raw = torch.from_numpy(np.stack(list(pool.map(read, paths, chunksize=256))))
    out = _standardize(raw).half()
    torch.save(out, path)
    return out


def query_thumbs(split_name: str) -> torch.Tensor:
    if split_name != 'test':
        return frame_thumbs(split_name)[frame_descriptors(split_name)['index'] == 0].to(DEVICE)
    px = features.pixels('test').to(DEVICE).float()
    small = torch.nn.functional.adaptive_avg_pool2d(px, (THUMB[1], THUMB[0])).permute(0, 2, 3, 1)
    return _standardize(small).half()


FINE = (64, 40)       # width, height of the re-ranking descriptor


def fine_thumbs(split_name: str) -> torch.Tensor:
    """uint8 [frames, 40, 64, 3] low-resolution copy of every frame (pixel-store order), cached."""
    path = features.CACHE / f'fine_{split_name}.pt'
    if path.exists():
        return torch.load(path)
    from worldnav import frames

    store = frames.pixel_store(split_name)
    out = torch.empty(len(store), FINE[1], FINE[0], 3, dtype=torch.uint8)
    for start in range(0, len(store), 8192):
        x = torch.from_numpy(np.ascontiguousarray(store[start:start + 8192])).to(DEVICE).float()
        out[start:start + len(x)] = torch.nn.functional.adaptive_avg_pool2d(x, (FINE[1], FINE[0])).round().byte().permute(0, 2, 3, 1).cpu()
    torch.save(out, path)
    return out


def fine_query(split_name: str) -> torch.Tensor:
    if split_name != 'test':
        return fine_thumbs(split_name)[frame_descriptors(split_name)['index'] == 0]
    px = features.pixels('test').to(DEVICE).float()
    return torch.nn.functional.adaptive_avg_pool2d(px, (FINE[1], FINE[0])).round().byte().permute(0, 2, 3, 1).cpu()


@torch.no_grad()
def handover(bank: Bank, query, exclude, mirror=False):
    """The tracker's end-point proposal, one token per query: [Q, 1, F].

    The best predecessor candidate (last frame of a bank segment followed by a missing index) is
    taken as the frame right before the query picture. The next bank segment after it then starts
    where the query's trajectory ends whenever exactly one index is missing between them.
    Everything is expressed in the query's own frame: the predecessor's last pose advanced by its
    last step. Confidence features let the head decide when to trust the proposal.
    """
    seg, idx, sim = bank.retrieve_predecessor(query, exclude, k=2)
    best = seg[:, 0]
    world, n = bank.world[best], bank.length[best]
    rows = torch.arange(len(best), device=DEVICE)
    last, before = world[rows, n - 1], world[rows, (n - 2).clamp_min(0)]
    start = torch.cat([last[:, :2] + (last[:, :2] - before[:, :2]), last[:, 2:]], 1)          # one step past the predecessor
    first, gap = bank.following[best], bank.gap[best]
    skip = first[:, 0] == exclude
    nxt = torch.where(skip, first[:, 1], first[:, 0])
    gap = torch.where(skip, gap[:, 1], gap[:, 0])
    known = (nxt >= 0) & (gap == 2)
    nw, nn = bank.world[nxt.clamp_min(0)], bank.length[nxt.clamp_min(0)]
    end = nw[:, 0]
    d = end[:, :2] - start[:, :2]
    c, s = start[:, 2].cos(), start[:, 2].sin()
    flip = -1.0 if mirror else 1.0
    ex, ey = c * d[:, 0] + s * d[:, 1], flip * (-s * d[:, 0] + c * d[:, 1])
    turn = end[:, 2] - start[:, 2]
    straight = d.norm(dim=-1)
    pred_speed = (last[:, :2] - before[:, :2]).norm(dim=-1)
    next_speed = (nw[:, 1:4, :2] - nw[:, :3, :2]).norm(dim=-1).mean(-1)
    speed = ((pred_speed + next_speed) / 2).clamp_min(0.02)
    k = known.double()
    # the predecessor alone already tells the recent speed and how its recording has been moving
    turn_in = before[:, 2] - last[:, 2]
    recent = (world[rows, (n - 1).clamp_min(0), :2] - world[rows, (n - 4).clamp_min(0), :2]).norm(dim=-1) / (n - 1).clamp(1, 3)
    lengths = torch.cat([torch.stack([ex, ey, straight, straight / speed / 10, next_speed], -1) * k[:, None],
                         torch.stack([pred_speed, recent, (n - 1) * recent / 10], -1)], -1)
    plain = torch.stack([k, sim[:, 0].double(), (sim[:, 0] - sim[:, 1]).double(), flip * turn.sin() * k, turn.cos() * k,
                         (gap == 1).double(), (gap >= 3).double(), (nxt < 0).double(), flip * turn_in.sin(), turn_in.cos()], -1)
    return torch.cat([plain, lengths / 4, fourier(lengths)], -1)[:, None].half()


def handover_group(bank: Bank, split_name: str, mirror: bool = False) -> torch.Tensor:
    query = torch.cat([query_descriptors(split_name), query_thumbs(split_name)], 1)
    own = bank.segment_of.get(split_name)
    exclude = torch.as_tensor(own, device=DEVICE) if own is not None else torch.full((len(query),), -1, device=DEVICE)
    return handover(bank, query, exclude, mirror)
