"""Text-conditioned grounding maps from SigLIP2, whose image and text embeddings share one space.

Each image patch is mapped into that space with the pooling head's value path (attention weight 1 on
the patch, then the head's layernorm + MLP), as in MaskCLIP. Its cosine similarity with the whole
instruction and with the instruction's final clause (where it says where to stop) gives two
GRID x GRID heat maps per episode: where in the picture the instruction points.

    python -m worldnav.grounding        # build caches for every split
"""

from __future__ import annotations

import re

import torch
import torch.nn.functional as F

from worldnav import features

DEVICE = torch.device('cuda')
MODEL = 'google/siglip2-so400m-patch14-224'
GRID = 8


def final_clause(text: str) -> str:
    """The instruction's last sentence (where it says where to stop); the last two if the last one is very short."""
    parts = [p for p in re.split(r'(?<=[.;!])\s+', text.strip()) if p]
    if not parts:
        return text
    if len(parts) > 1 and len(parts[-1].split()) < 5:
        return ' '.join(parts[-2:])
    return parts[-1]


@torch.no_grad()
def patch_embeddings(model, split_name: str, batch: int = 256) -> torch.Tensor:
    """[pictures, GRID*GRID, D] unit-norm patch embeddings in the shared space."""
    vision, head = model.vision_model, model.vision_model.head
    d = head.attention.embed_dim
    w_v, b_v = head.attention.in_proj_weight[2 * d:], head.attention.in_proj_bias[2 * d:]
    px = features.pixels(split_name)
    mean = std = torch.tensor([0.5] * 3, device=DEVICE).view(1, 3, 1, 1)
    out = []
    for start in range(0, len(px), batch):
        x = px[start:start + batch].to(DEVICE).float() / 255
        x = F.interpolate(x, size=(224, 224), mode='bilinear', antialias=True, align_corners=False)
        hidden = vision(pixel_values=((x - mean) / std).half()).last_hidden_state            # [B, 256, D]
        v = head.attention.out_proj(F.linear(hidden, w_v, b_v))
        v = v + head.mlp(head.layernorm(v))
        side = int(v.shape[1] ** 0.5)
        v = F.adaptive_avg_pool2d(v.transpose(1, 2).reshape(len(x), -1, side, side).float(), GRID).flatten(2).transpose(1, 2)
        out.append(F.normalize(v, dim=-1).half().cpu())
    return torch.cat(out)


@torch.no_grad()
def text_embeddings(model, tokenizer, texts, batch: int = 1024) -> torch.Tensor:
    out = []
    for start in range(0, len(texts), batch):
        enc = tokenizer(texts[start:start + batch], padding='max_length', truncation=True, max_length=64, return_tensors='pt').to(DEVICE)
        emb = model.get_text_features(**enc)
        emb = emb if torch.is_tensor(emb) else emb.pooler_output
        out.append(F.normalize(emb.float(), dim=-1).half().cpu())
    return torch.cat(out)


def maps(split_name: str):
    """-> {'patch': [pictures, 64, D], 'text': [episodes, 2, D]} (cached)."""
    path = features.CACHE / f'grounding_{split_name}.pt'
    if path.exists():
        return torch.load(path)
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(MODEL, dtype=torch.float16).to(DEVICE).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    texts = list(features.texts(split_name))
    out = {'patch': patch_embeddings(model, split_name),
           'text': torch.stack([text_embeddings(model, tokenizer, [t.lower() for t in texts]),
                                text_embeddings(model, tokenizer, [final_clause(t).lower() for t in texts])], 1)}
    torch.save(out, path)
    return out


def group(split_name: str, picture: torch.Tensor) -> torch.Tensor:
    """Per-episode grounding features [episodes, 2, GRID*GRID + 2]: the two heat maps (z-scored) plus their peak value and spread."""
    m = maps(split_name)
    patch, text = m['patch'].to(DEVICE), m['text'].to(DEVICE)
    out = []
    for start in range(0, len(text), 4096):
        rows = torch.arange(start, min(start + 4096, len(text)), device=DEVICE)
        sim = torch.einsum('epd,etd->etp', patch[picture[rows]].float(), text[rows].float())          # [E, 2, 64]
        z = (sim - sim.mean(-1, keepdim=True)) / sim.std(-1, keepdim=True).clamp_min(1e-4)
        out.append(torch.cat([z, sim.amax(-1, keepdim=True) * 10, sim.std(-1, keepdim=True) * 100], -1).half())
    return torch.cat(out)


if __name__ == '__main__':
    for name in ('val_seen', 'val_unseen', 'test', 'train'):
        m = maps(name)
        print(name, {k: tuple(v.shape) for k, v in m.items()}, flush=True)
