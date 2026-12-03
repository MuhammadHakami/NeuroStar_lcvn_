"""Fine-tunable backbone: pretrained Qwen3-VL with LoRA adapters.

The model reads the picture and the instruction together; a small set of learned queries reads
its final hidden states and hands the result to the temporal head as context tokens. Pictures
are patchified on the GPU (checked equal to the official processor), so no data loader is needed.
"""

from __future__ import annotations

import torch
from torch import nn

from worldnav import data, features, inputs

DEVICE = torch.device('cuda')
CACHE = features.CACHE
MODELS = {'qwen2b': 'Qwen/Qwen3-VL-2B-Instruct', 'qwen4b': 'Qwen/Qwen3-VL-4B-Instruct', 'qwen8b': 'Qwen/Qwen3-VL-8B-Instruct'}
PATCH, MERGE = 16, 2
ADAPTED = (r'.*(language_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)'
           r'|visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.linear_fc[12]))')


def image_tokens(scale: int) -> int:
    return (features.HEIGHT * scale // PATCH) * (features.WIDTH * scale // PATCH) // MERGE ** 2


def tokenize(model_name: str, split_name: str, scale: int, mirror: bool = False):
    """Prompt token ids of every episode of a split: (ids [E, L] right padded, mask [E, L])."""
    path = CACHE / f"prompt_{model_name.replace('/', '--')}_{scale}_{split_name}{'_mirror' if mirror else ''}.pt"
    if path.exists():
        return torch.load(path)
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(model_name)
    proc.tokenizer.padding_side = 'right'
    picture = '<|image_pad|>' * image_tokens(scale)
    prompts = [proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': t}]}],
                                        add_generation_prompt=True).replace('<|image_pad|>', picture)
               for t in (map(features.mirror_text, features.texts(split_name)) if mirror else features.texts(split_name))]
    enc = proc.tokenizer(prompts, padding=True, return_tensors='pt')
    out = (enc['input_ids'], enc['attention_mask'].bool())
    torch.save(out, path)
    return out


def raw_context(model_name: str, split_name: str, scale: int, mirror: bool = False, frozen_grid: int = 0) -> inputs.Context:
    """Context whose groups are the raw inputs: pictures (per image), prompt ids and mask (per episode).

    `frozen_grid` > 0 (hybrid) appends the frozen encoders' tokens of `inputs.load`; they pass the backbone untouched.
    """
    ids, mask = tokenize(model_name, split_name, scale, mirror)
    pixels = features.pixels(split_name).to(DEVICE)
    context = inputs.Context([pixels.flip(-1) if mirror else pixels, ids.to(DEVICE), mask.to(DEVICE)], [True, False, False],
                             inputs.picture_rows(split_name))
    if frozen_grid:
        cached = inputs.load(split_name, frozen_grid, mirror)
        context.groups += cached.groups
        context.per_image += cached.per_image
    return context


def _batched_vision_attention(self, hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, **kwargs):
    """Drop-in for the library's vision attention when every picture has the same number of patches.

    The library attends one picture at a time in a Python loop; equal-sized pictures can be
    attended as one batch. Same arithmetic, checked in `_self_check`.
    """
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision

    total, each = hidden_states.shape[0], int(cu_seqlens[1] - cu_seqlens[0])
    q, k, v = self.qkv(hidden_states).reshape(total, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
    split = lambda t: t.reshape(total // each, each, self.num_heads, -1).transpose(1, 2)
    out = nn.functional.scaled_dot_product_attention(split(q), split(k), split(v))
    return self.proj(out.transpose(1, 2).reshape(total, -1))


class Backbone(nn.Module):
    def __init__(self, model_name, rank=32, queries=32, width=512, scale=2, dropout=0.1, batched_vision=True):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel

        base = AutoModel.from_pretrained(model_name, dtype=torch.bfloat16, attn_implementation='sdpa')
        self.image_token = base.config.image_token_id
        if batched_vision:
            import types
            for block in base.visual.blocks:
                block.attn.forward = types.MethodType(_batched_vision_attention, block.attn)
        self.vlm = get_peft_model(base, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=ADAPTED))
        self.scale = scale
        self.reduce = nn.Sequential(nn.LayerNorm(base.config.text_config.hidden_size), nn.Linear(base.config.text_config.hidden_size, width))
        self.queries = nn.Parameter(torch.randn(queries, width) * 0.02)
        layer = nn.TransformerDecoderLayer(width, 8, 4 * width, dropout=dropout, batch_first=True, norm_first=True)
        self.read = nn.TransformerDecoder(layer, 2)
        self.shape = [(queries, width)]

    def patches(self, pixels):
        """uint8 [B, 3, H, W] -> the processor's flattened patch rows and the grid of each picture."""
        x = pixels.float()
        if self.scale != 1:
            x = nn.functional.interpolate(x, scale_factor=self.scale, mode='bicubic', align_corners=False).clamp(0, 255)
        x = (x / 255 - 0.5) / 0.5
        b, c, h, w = x.shape
        gh, gw = h // PATCH, w // PATCH
        rows = (x[:, None].expand(-1, 2, -1, -1, -1)
                .reshape(b, 1, 2, c, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
                .permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9).reshape(b * gh * gw, c * 2 * PATCH * PATCH))
        return rows, torch.tensor([[1, gh, gw]], device=x.device).expand(b, -1)

    def forward(self, pixels, ids, mask):
        """-> the single context group expected by the head: [[B, queries, width]]."""
        used = int(mask.sum(1).max())
        ids, mask = ids[:, :used], mask[:, :used]
        rows, grid = self.patches(pixels)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hidden = self.vlm(input_ids=ids, attention_mask=mask.long(), pixel_values=rows.to(torch.bfloat16),
                              image_grid_thw=grid, mm_token_type_ids=(ids == self.image_token).long()).last_hidden_state
        memory = self.reduce(hidden.float())
        return [self.read(self.queries.expand(len(ids), -1, -1), memory, memory_key_padding_mask=~mask)]

    def trained_state(self):
        return {k: v for k, v in self.state_dict().items() if 'lora_' in k or not k.startswith('vlm.')}


class Live:
    """A raw Context seen through a backbone: `batch` returns head-ready context groups."""

    def __init__(self, raw: inputs.Context, backbone: Backbone):
        self.raw, self.backbone = raw, backbone

    def __len__(self):
        return len(self.raw)

    @torch.no_grad()
    def batch(self, episodes):
        training = self.backbone.training
        self.backbone.eval()
        raw = self.raw.batch(episodes)
        out = self.backbone(*raw[:3]) + raw[3:]          # groups after the first three (memory tokens) pass through
        self.backbone.train(training)
        return out


def _self_check():
    """The batched vision attention must reproduce the library's per-picture attention."""
    import time

    name = MODELS['qwen2b']
    raw = raw_context(name, 'val_unseen', 1)
    batch = raw.batch(torch.arange(32, device=DEVICE))
    outs = []
    for fast in (False, True):
        torch.manual_seed(0)
        model = Backbone(name, scale=1, batched_vision=fast).to(DEVICE).eval()
        with torch.no_grad():
            model(*batch)
            torch.cuda.synchronize(); start = time.time()
            outs.append(model(*batch)[0])
            torch.cuda.synchronize(); print('batched' if fast else 'library', f'forward {time.time() - start:.3f}s')
        del model
    gap = (outs[0] - outs[1]).abs().max().item()
    print(f'max abs difference {gap:.4f} on outputs of scale {outs[0].abs().mean().item():.3f}')
    assert gap < 0.05 * outs[0].abs().mean().item()


if __name__ == '__main__':
    _self_check()
