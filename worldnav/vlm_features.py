"""Frozen Qwen3-VL features: picture and instruction read together, so the instruction tokens attend to the image.

Per episode: the final prompt token and the mean over instruction tokens, from the last layer and from a
middle layer (4 x hidden). No fine-tuning.

    python -m worldnav.vlm_features
"""

from __future__ import annotations

import torch

from worldnav import features, inputs, vlm

DEVICE = torch.device('cuda')
MODEL = vlm.MODELS['qwen2b']
SCALE = 1
MIDDLE = 18


@torch.no_grad()
def encode(split_name: str, batch: int = 96, mirror: bool = False) -> torch.Tensor:
    path = features.CACHE / f"vlmfeat_{MODEL.replace('/', '--')}_{split_name}{'_mirror' if mirror else ''}.pt"
    if path.exists():
        return torch.load(path)
    from transformers import AutoModel

    model = AutoModel.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation='sdpa').to(DEVICE).eval()
    patcher = vlm.Backbone.__new__(vlm.Backbone)
    patcher.scale = SCALE
    ids, mask = vlm.tokenize(MODEL, split_name, SCALE, mirror)
    pixels = features.pixels(split_name)
    picture = inputs.picture_rows(split_name).cpu()
    image_token = model.config.image_token_id
    out = torch.empty(len(ids), 4, model.config.text_config.hidden_size, dtype=torch.float16)
    for start in range(0, len(ids), batch):
        rows = torch.arange(start, min(start + batch, len(ids)))
        used = int(mask[rows].sum(1).max())
        i, m = ids[rows, :used].to(DEVICE), mask[rows, :used].to(DEVICE)
        px = pixels[picture[rows]].to(DEVICE)
        if mirror:
            px = px.flip(-1)
        patches, grid = vlm.Backbone.patches(patcher, px)
        result = model(input_ids=i, attention_mask=m.long(), pixel_values=patches.to(torch.bfloat16), image_grid_thw=grid,
                       mm_token_type_ids=(i == image_token).long(), output_hidden_states=True)
        last = (m.sum(1) - 1)
        after_image = torch.cumsum((i == image_token).long(), 1) == (i == image_token).sum(1, keepdim=True)   # tokens after the picture
        text = (after_image & m & (i != image_token)).unsqueeze(-1).float()
        for k, hidden in enumerate((result.hidden_states[-1], result.hidden_states[MIDDLE])):
            hidden = hidden.float()
            out[rows, 2 * k] = hidden[torch.arange(len(rows)), last].half().cpu()
            out[rows, 2 * k + 1] = ((hidden * text).sum(1) / text.sum(1).clamp_min(1)).half().cpu()
        if start % (batch * 100) == 0:
            print(f'  {split_name} {start}/{len(ids)}', flush=True)
    torch.save(out, path)
    return out


if __name__ == '__main__':
    import sys
    mirror = '--mirror' in sys.argv
    for name in ('val_seen', 'val_unseen', 'test', 'train'):
        f = encode(name, mirror=mirror)
        print(name, tuple(f.shape), flush=True)
