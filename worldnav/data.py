"""LCVN episodes as local-frame pose arrays.

Every episode is expressed in the frame of its initial pose: poses[i, 0] == (0, 0, 0).
The three instruction styles of one trajectory share a row in `traj` (via `traj_index`).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / 'data/meta_release'
FRAMES = ROOT / 'data/lcvn'
SPLITS = {'train': 'training', 'val_seen': 'validation_seen', 'val_unseen': 'validation_unseen'}
MAX_POSES = 65            # 64 actions is the submission limit
STYLES = ('concise', 'intricate', 'landmark')
SOURCES = ('huron', 'recon', 'gostanford', 'scand', 'tartan')


def source_of(scene: str) -> int:
    if scene == 'jackal':
        return 1
    if scene == 'random':
        return 3
    if re.match(r'^[A-Z][a-z]{2}-\d\d-20\d\d', scene):
        return 0
    if re.match(r'^2021\d{4}$', scene):
        return 4
    return 2


@dataclass
class Split:
    name: str
    episode_id: list          # [E] official ids (trajectory id + style suffix)
    instruction: list         # [E]
    style: np.ndarray         # [E] 0 concise, 1 intricate, 2 landmark
    traj_index: np.ndarray    # [E] row of the shared trajectory
    traj_id: list             # [N] id without the style suffix
    image: list               # [N] path of the initial frame
    source: np.ndarray        # [N] index into SOURCES
    recording: list           # [N] recording the segment was cut from
    poses: np.ndarray         # [N, MAX_POSES, 3] (x, y, yaw), zero padded
    world: np.ndarray         # [N, MAX_POSES, 3] the same poses in the recording's own frame
    length: np.ndarray        # [N] number of valid poses

    def __len__(self):
        return len(self.episode_id)


def to_local(xy: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """World poses -> [T, 3] poses in the frame of the first one, yaw unwrapped."""
    c, s = np.cos(yaw[0]), np.sin(yaw[0])
    d = xy - xy[0]
    turn = np.arctan2(np.sin(np.diff(yaw)), np.cos(np.diff(yaw)))
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1],
                     np.concatenate([[0.0], np.cumsum(turn)])], 1)


def load(name: str) -> Split:
    raw = torch.load(META / f'{SPLITS[name]}.pt', weights_only=False)
    ids = raw['trajectory_id']
    rows, traj_id, image, source, recording, poses, world, length = {}, [], [], [], [], [], [], []
    traj_index, style = np.zeros(len(ids), np.int64), np.zeros(len(ids), np.int64)
    for e, episode in enumerate(ids):
        base, suffix = episode.rsplit('_', 1)
        style[e] = int(suffix)
        if base not in rows:
            rows[base] = len(traj_id)
            cond = raw['conditions'][e].double().numpy()
            local = to_local(cond[:, :2], 2 * np.arctan2(cond[:, 6], cond[:, 3]))
            padded, recorded = np.zeros((MAX_POSES, 3)), np.zeros((MAX_POSES, 3))
            padded[:len(local)] = local
            recorded[:len(local)] = np.c_[cond[:, :2], 2 * np.arctan2(cond[:, 6], cond[:, 3])]
            world.append(recorded)
            traj_id.append(base)
            image.append(str(FRAMES / name / episode / '0.jpg'))
            source.append(source_of(raw['scene'][e]))
            # ids look like <recording>_<segment>_<a>_<b>; keep the recording part
            recording.append(base.rsplit('_', 3)[0] if source[-1] != 4 else base.rsplit('_', 1)[0])
            poses.append(padded)
            length.append(len(local))
        traj_index[e] = rows[base]
    if not Path(image[0]).exists():          # TartanDrive folders name their frames 0000.jpg
        image = [path[:-len('0.jpg')] + '0000.jpg' for path in image]
    return Split(name, list(ids), list(raw['instruction']), style, traj_index, traj_id, image,
                 np.array(source), recording, np.stack(poses), np.stack(world), np.array(length))


def folds(split: Split, k: int = 5, seed: int = 0, by_recording: bool = False) -> np.ndarray:
    """Per-trajectory fold id, stratified by source (optionally keeping recordings whole).

    WORLDNAV_FOLDS selects a harder protocol for every caller at once (OOD analysis, `worldnav.ood`):
    'recording' keeps all clips of a recording in one fold, 'day' keeps a whole recording day together
    (TartanDrive recordings are named <day>_<drive>_...).
    """
    mode = os.environ.get('WORLDNAV_FOLDS', 'recording' if by_recording else '')
    assert mode in ('', 'recording', 'day'), mode
    key = (lambda r: split.recording[r].split('_')[0]) if mode == 'day' else (lambda r: split.recording[r])
    rng = np.random.default_rng(seed)
    out = np.zeros(len(split.traj_id), np.int64)
    for src in np.unique(split.source):
        rows = np.flatnonzero(split.source == src)
        if mode:
            names = sorted({key(r) for r in rows})
            assign = dict(zip(names, rng.permutation(len(names)) % k))
            out[rows] = [assign[key(r)] for r in rows]
        else:
            out[rows] = rng.permutation(len(rows)) % k
    return out
