"""Frozen pretrained-encoder features, cached under data/cache/.

    python -m worldnav.features text  BAAI/bge-large-en-v1.5
    python -m worldnav.features image facebook/dinov2-large
"""

from __future__ import annotations

import io
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import torch

from worldnav import data

CACHE = data.ROOT / 'data/cache'
TEST = data.ROOT / 'data/test/test'
DEVICE = torch.device('cuda')
WIDTH, HEIGHT = 256, 160   # test inputs are every frame squashed to 256x160, then padded with white rows to 256x256
BAR = 48                   # white rows above and below the content of a test image


class _NumpyOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split('.')[0] == 'numpy' or (module, name) == ('_codecs', 'encode'):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'blocked {module}.{name}')


def test_episodes():
    """-> (episode ids, instructions, image paths) of the Phase 2 test inputs."""
    ids = sorted(p.name for p in TEST.iterdir())
    text = [_NumpyOnly(io.BytesIO((TEST / e / 'traj_data.pkl').read_bytes())).load()['instruction'] for e in ids]
    return ids, text, [str(TEST / e / '0.jpg') for e in ids]


def texts(split: str):
    return test_episodes()[1] if split == 'test' else data.load(split).instruction


def mirror_text(text: str) -> str:
    """The instruction for the left-right mirrored scene: swap every 'left' and 'right', keeping case."""
    def swap(match):
        word = match.group(0)
        other = 'right' if word.lower() == 'left' else 'left'
        return other.upper() if word.isupper() else other.capitalize() if word[0].isupper() else other
    # whole words only (not 'brightly'), and not 'right' in the sense of 'exactly' (right next to, right in front)
    return re.sub(r'\b(left|right)(?=ward|most|hand|\b)(?! (next to|in front|beside|behind|there|here|away|up to|above|below)\b)',
                  swap, text, flags=re.IGNORECASE)


def image_paths(split: str):
    """One path per unique picture (test: one per episode, duplicates are resolved by the caller)."""
    return test_episodes()[2] if split == 'test' else data.load(split).image


def pixels(split: str) -> torch.Tensor:
    """All initial frames of a split as uint8 [N, 3, HEIGHT, WIDTH] in the test layout, cached."""
    path = CACHE / f'pixels_{split}.pt'
    if path.exists():
        return torch.load(path)
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    def read(p):
        picture = Image.open(p).convert('RGB')
        if split == 'test':
            padded = np.asarray(picture)
            assert padded.shape == (WIDTH, WIDTH, 3) and padded[:BAR - 2].min() > 200 and padded[-BAR + 2:].min() > 200, p
            return padded[BAR:BAR + HEIGHT]
        return np.asarray(picture.resize((WIDTH, HEIGHT), Image.BICUBIC))

    with ThreadPoolExecutor(16) as pool:
        out = torch.from_numpy(np.stack(list(pool.map(read, image_paths(split))))).permute(0, 3, 1, 2).contiguous()
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return out


@torch.no_grad()
def encode_text(model_name: str, split: str, batch: int = 256, mirror: bool = False) -> dict:
    """-> {'cls', 'mean', 'last'}: three poolings of the final hidden states, float16 [E, D]."""
    path = CACHE / f"text_{model_name.replace('/', '--')}_{split}{'_mirror' if mirror else ''}.pt"
    if path.exists():
        return torch.load(path)
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16).to(DEVICE).eval()
    sentences = [mirror_text(t) for t in texts(split)] if mirror else texts(split)
    order = np.argsort([len(s) for s in sentences])
    out = {k: torch.empty(len(sentences), model.config.hidden_size, dtype=torch.float16) for k in ('cls', 'mean', 'last')}
    for start in range(0, len(order), batch):
        rows = order[start:start + batch]
        enc = tok([sentences[i] for i in rows], padding=True, truncation=True, max_length=512, return_tensors='pt').to(DEVICE)
        hidden = model(**enc).last_hidden_state
        mask = enc['attention_mask'].unsqueeze(-1).to(hidden.dtype)
        final = enc['attention_mask'].sum(1) - 1 if tok.padding_side == 'right' else torch.full((len(rows),), hidden.shape[1] - 1, device=DEVICE)
        out['cls'][rows] = hidden[:, 0].cpu()
        out['mean'][rows] = ((hidden * mask).sum(1) / mask.sum(1)).cpu()
        out['last'][rows] = hidden[torch.arange(len(rows)), final].cpu()
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return out


@torch.no_grad()
def encode_image(model_name: str, split: str, batch: int = 256, size: int = 224, grid: int = 4, mirror: bool = False) -> dict:
    """-> {'cls', 'mean', 'grid'}: class token, mean patch token and a grid x grid pooled patch map."""
    path = CACHE / f"image_{model_name.replace('/', '--')}_{size}{'' if grid == 4 else f'_g{grid}'}_{split}{'_mirror' if mirror else ''}.pt"
    if path.exists():
        return torch.load(path)
    from transformers import AutoModel

    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16)
    model = getattr(model, 'vision_model', model).to(DEVICE).eval()
    px = pixels(split)
    # every encoder used here expects ImageNet statistics except SigLIP (0.5 / 0.5)
    siglip = 'siglip' in model_name.lower()
    mean = torch.tensor([0.5] * 3 if siglip else [0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.5] * 3 if siglip else [0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    out = None
    for start in range(0, len(px), batch):
        x = px[start:start + batch].to(DEVICE).float() / 255
        if mirror:
            x = x.flip(-1)
        x = torch.nn.functional.interpolate(x, size=(size, size), mode='bilinear', antialias=True, align_corners=False)
        result = model(pixel_values=((x - mean) / std).half())
        hidden = result.last_hidden_state
        side = int((hidden.shape[1]) ** 0.5)
        patches = hidden[:, hidden.shape[1] - side * side:]                 # drop class / register tokens
        cls = result.pooler_output if siglip else hidden[:, 0]
        pooled = torch.nn.functional.adaptive_avg_pool2d(patches.transpose(1, 2).reshape(len(x), -1, side, side).float(), grid)
        feats = {'cls': cls, 'mean': patches.mean(1), 'grid': pooled.flatten(2).transpose(1, 2)}
        if out is None:
            out = {k: torch.empty(len(px), *v.shape[1:], dtype=torch.float16) for k, v in feats.items()}
        for k, v in feats.items():
            out[k][start:start + len(x)] = v.half().cpu()
    torch.save(out, path)
    return out


if __name__ == '__main__':
    kind, name = sys.argv[1], sys.argv[2]
    splits = sys.argv[3:] or ['val_seen', 'val_unseen', 'test', 'train']
    for split_name in splits:
        feats = (encode_text if kind == 'text' else encode_image)(name, split_name)
        print(kind, name, split_name, {k: tuple(v.shape) for k, v in feats.items()}, flush=True)
