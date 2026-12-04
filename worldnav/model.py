"""Temporal System-One decision head.

One tick per pose. A recurrent core carries the episode through time; at every tick four small
heads read its output and each selects one option of its question (`tokens.py`). The backbone's
image and text tokens are written into the core's long-term memory once, before the first tick.

The core is the Continuous Memory Machine cell (SakanaAI/continuous-memory-machines, imported
from the pinned checkout in external/cmm; it has no released weights, so it is trained here).
`core='gru'` swaps in a plain GRU that reads the same context, as the control for ablation.
"""

from __future__ import annotations

import sys

import torch
import torch.nn.functional as F
from torch import nn

from worldnav import data, tokens

sys.path.insert(0, str(data.ROOT / 'external/cmm'))
from models.cells.cmm import ContinuousMemoryMachine  # noqa: E402


class GRUCore(nn.Module):
    """Control core: a GRU whose input is the tick input plus attention over the context tokens."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.attend = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.cell = nn.GRUCell(2 * d, d)
        self.norm = nn.LayerNorm(d)

    def start(self, context):
        return (context.mean(1), context)

    def forward(self, x, state):
        hidden, context = state
        read = self.attend((hidden + x)[:, None], context, context, need_weights=False)[0][:, 0]
        hidden = self.cell(torch.cat([x, read], -1), hidden)
        return self.norm(hidden), (hidden, context)


def plastic_cells():
    """The cell modules of SakanaAI/plastic-rnns (external/plastic-rnns). Its package is called `models`, like the CMM
    library's (same code family), so its files are loaded one by one under their own names."""
    import importlib.util
    folder, loaded, shared = data.ROOT / 'external/plastic-rnns/models/cells', {}, ('base', 'rnn')
    saved = {name: sys.modules.get(f'models.cells.{name}') for name in shared}
    try:
        for name in ('base', 'rnn', 'stpn', 'ctm'):
            spec = importlib.util.spec_from_file_location(f'plastic_rnns_{name}', folder / f'{name}.py')
            loaded[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(loaded[name])
            if name in shared:                                  # the other files import these two as models.cells.<name>
                sys.modules[f'models.cells.{name}'] = loaded[name]
    finally:
        for name, module in saved.items():
            sys.modules.pop(f'models.cells.{name}', None) if module is None else sys.modules.__setitem__(f'models.cells.{name}', module)
    return loaded


class PlasticCore(nn.Module):
    """Post-deadline comparison cores from SakanaAI/plastic-rnns ("Differentiable Plastic Recurrent Neural Networks"),
    trained here like the others (the repository releases no weights). The cell reads the tick input plus attention
    over the context tokens, as the GRU control does. Fast weights are width x width per episode, so these cells run
    at width 256 and a linear layer brings their output to d.
      prnn  plastic RNN, Hebbian trace (Miconi et al. 2018)      stpn  short-term plasticity network
      ctm   Continuous Thought Machine, no plasticity             pctm  Plastic CTM (synchrony as fast weights)"""

    def __init__(self, kind, d, heads, dropout, memory_length, width=256):
        super().__init__()
        cells = plastic_cells()
        self.attend = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.cell = {'prnn': lambda: cells['rnn'].PlasticRNNCell(2 * d, width, dropout=dropout),
                     'stpn': lambda: cells['stpn'].STPNCell(2 * d, width, dropout=dropout),
                     'ctm': lambda: cells['ctm'].ContinuousThoughtMachineCell(2 * d, width, memory_length, dropout, plastic=False),
                     'pctm': lambda: cells['ctm'].ContinuousThoughtMachineCell(2 * d, width, memory_length, dropout, plastic=True)}[kind]()
        self.out = nn.Linear(width, d)
        self.norm = nn.LayerNorm(d)

    def start(self, context):
        return (context.mean(1), tuple(t.expand(len(context), *t.shape[1:]) for t in self.cell.initialize_state()), context)

    def forward(self, x, state):
        last, inner, context = state
        read = self.attend((last + x)[:, None], context, context, need_weights=False)[0][:, 0]
        out, inner = self.cell(torch.cat([x, read], -1), inner)
        out = self.out(out)
        return self.norm(out), (out, inner, context)


class CMMCore(nn.Module):
    def __init__(self, d, heads, dropout, context_tokens, memory_length, layers):
        super().__init__()
        self.cell = ContinuousMemoryMachine(
            d_input=d, d_model=d, memory_length=memory_length, dropout=dropout,
            num_long_term_memory_tokens=context_tokens, memory_transformer_layers=layers, num_heads=heads)

    def start(self, context):
        batch = context.shape[0]
        activated, short, long, alpha, beta, sync = self.cell.initialize_state()
        grow = lambda t: t.expand(batch, *t.shape[1:]).contiguous()
        return (grow(activated), grow(short), long + context, grow(alpha), grow(beta), grow(sync))

    def forward(self, x, state):
        return self.cell(x, state)


class KenyonCode(nn.Module):
    """Mushroom-body code for every context token (post-deadline variant, off by default): a fixed sparse random
    expansion (each Kenyon cell reads `fan_in` of the d inputs), a winner-take-all that keeps the most active 5%
    (the global inhibition of the APL neuron), and a learned readout. The wiring is never trained.
    `dendrites` > 0 adds active dendrites (Iyer et al. 2022): each cell has that many fixed random segments that
    read the mean context token (picture and instruction), and the best-matching segment scales the cell's drive
    before the winner-take-all, so the instruction and the scene decide which cells may fire."""

    def __init__(self, d, cells=4096, fan_in=7, active=0.05, dendrites=0):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.register_buffer('wiring', torch.zeros(cells, d).scatter_(1, torch.rand(cells, d, generator=g).topk(fan_in, 1).indices, 1.0))
        self.register_buffer('segments', F.normalize(torch.randn(cells, dendrites, d, generator=g), dim=-1) if dendrites else None)
        self.winners, self.gain = int(cells * active), 2 * d ** 0.5
        self.readout = nn.Linear(cells, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        drive = x @ self.wiring.T
        if self.segments is not None:
            match = torch.einsum('bd,csd->bcs', F.normalize(x.mean(1), dim=-1), self.segments).amax(-1)
            drive = drive * torch.sigmoid(self.gain * match)[:, None]
        floor = drive.topk(self.winners, -1).values[..., -1:]
        return self.norm(self.readout((drive - floor).clamp_min(0)))          # the head reads the context only through this code


class TemporalHead(nn.Module):
    def __init__(self, context_shape, centers, d=384, heads=8, dropout=0.1, core='cmm', memory_length=10, layers=2, fuse=0, ltm=0, kenyon=0):
        super().__init__()
        self.options = [len(c) for c in centers]
        self.register_buffer('step_size', centers[0].float().clamp(max=tokens.MAX_STEP_LENGTH))
        self.register_buffer('step_bend', centers[1].float())
        self.where = nn.Linear(3 + 2 + 3 * 14, d)       # the pose its own answers have reached so far
        self.project = nn.ModuleList([nn.Sequential(nn.LayerNorm(width), nn.Linear(width, d)) for _, width in context_shape])
        count = sum(n for n, _ in context_shape)
        self.kind = nn.Parameter(torch.randn(count, d) * 0.02)
        self.context_norm = nn.LayerNorm(d)
        self.kenyon = KenyonCode(d, dendrites=4 * (kenyon == 2)) if kenyon else None
        # optional fusion of all context tokens, read out into `ltm` tokens for the core's long-term memory
        self.fuse = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True), fuse) if fuse else None
        self.readers = nn.Parameter(torch.randn(ltm, d) * 0.02) if ltm else None
        self.read = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True) if ltm else None
        self.read_norm = nn.LayerNorm(d) if ltm else None
        count = ltm or count
        self.previous = nn.ModuleList([nn.Embedding(n + 1, d) for n in self.options])    # last row: no previous step
        self.tick = nn.Embedding(tokens.MAX_STEPS + 1, d)
        self.summary = nn.Linear(d, d)
        self.midway = nn.Parameter(torch.zeros(d))        # marks training examples that start partway along a trajectory
        self.core = (CMMCore(d, heads, dropout, count, memory_length, layers) if core == 'cmm' else GRUCore(d, heads, dropout) if core == 'gru'
                     else PlasticCore(core, d, heads, dropout, memory_length))
        self.questions = nn.ModuleList([nn.Linear(d, n) for n in self.options])
        self.stop = nn.Linear(d, 1)
        self.frame_proj = nn.Linear(1024, d)             # video-synced self-supervision (optional; DINOv2-large frame descriptors)
        self.tick_proj = nn.Linear(d, d)
        self.video_scale = nn.Parameter(torch.tensor(2.66))

    def context(self, groups):
        tokens_ = self.context_norm(torch.cat([p(g.float()) for p, g in zip(self.project, groups)], 1) + self.kind)
        if self.kenyon is not None:
            tokens_ = self.kenyon(tokens_)
        if self.fuse is not None:
            tokens_ = self.fuse(tokens_)
        if self.readers is not None:
            readers = self.readers.expand(len(tokens_), -1, -1)
            tokens_ = self.read_norm(readers + self.read(readers, tokens_, tokens_, need_weights=False)[0])
        return tokens_

    def _input(self, previous, tick, summary, pose):
        """pose [B, 4]: x, y, travel direction and distance travelled, integrated from the answers so far."""
        lengths = pose[:, [0, 1, 3]]
        code = torch.cat([lengths / 4, pose[:, 2:3].sin(), pose[:, 2:3].cos(), tokens.fourier(lengths)], -1)
        return sum(e(previous[:, i]) for i, e in enumerate(self.previous)) + self.tick.weight[tick] + summary + self.where(code)

    def _advance(self, pose, answers):
        size, direction = self.step_size[answers[:, 0]], pose[:, 2] + self.step_bend[answers[:, 1]]
        return torch.stack([pose[:, 0] + size * direction.cos(), pose[:, 1] + size * direction.sin(), direction, pose[:, 3] + size], -1)

    def _none(self, batch, device):
        return torch.tensor(self.options, device=device).expand(batch, -1)

    def forward(self, groups, answers, steps, midway=False):
        """Teacher-forced pass. answers [B, T, 3], steps [B] -> stop logits [B, T+1], per-question logits."""
        context = self.context(groups)
        state, summary = self.core.start(context), self.summary(context.mean(1))
        if midway:
            summary = summary + self.midway
        ticks = int(steps.max()) + 1
        previous = torch.cat([self._none(len(steps), answers.device)[:, None], answers[:, :ticks - 1]], 1)
        pose, outs = torch.zeros(len(steps), 4, device=answers.device), []
        for t in range(ticks):
            if t:
                pose = self._advance(pose, answers[:, t - 1])
            out, state = self.core(self._input(previous[:, t], t, summary, pose), state)
            outs.append(out)
        out = torch.stack(outs, 1)
        self._ticks = out
        return self.stop(out).squeeze(-1), [q(out) for q in self.questions]

    def sequence_logprob(self, groups, answers, steps):
        """Log-probability per tick of whole answer sequences [B], averaged over its ticks."""
        stop, logits = self(groups, answers, steps)
        ticks = stop.shape[1]
        at = torch.arange(ticks, device=stop.device)[None]
        moving, last = at < steps[:, None], at == steps[:, None]
        lp = (F.logsigmoid(stop.float()) * last + F.logsigmoid(-stop.float()) * moving).sum(1)
        answers = F.pad(answers, (0, 0, 0, 1))                 # the tick after the last step has no answer (masked)
        for i, l in enumerate(logits):
            pick = F.log_softmax(l.float(), -1).gather(-1, answers[:, :ticks, i:i + 1]).squeeze(-1)
            lp = lp + (pick * moving).sum(1)
        return lp / (steps + 1)

    def video_loss(self, frames, steps):
        """InfoNCE between the core's state at tick t and the frame recorded at pose t (needs a forward pass first)."""
        ticks = self._ticks.shape[1]
        valid = torch.arange(ticks, device=steps.device)[None] <= steps[:, None]
        a = F.normalize(self.tick_proj(self._ticks[valid]), dim=-1)
        b = F.normalize(self.frame_proj(frames[:, :ticks][valid].float()), dim=-1)
        if len(a) > 4096:
            keep = torch.randperm(len(a), device=a.device)[:4096]
            a, b = a[keep], b[keep]
        logits = self.video_scale.exp() * a @ b.T
        target = torch.arange(len(a), device=a.device)
        return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2

    def loss(self, groups, answers, steps, midway=False):
        stop, logits = self(groups, answers, steps, midway)
        ticks = stop.shape[1]
        at = torch.arange(ticks, device=stop.device)[None]
        alive, last = at <= steps[:, None], at == steps[:, None]
        stop_loss = (F.binary_cross_entropy_with_logits(stop, last.float(), reduction='none') * alive).sum() / alive.sum()
        moving = at < steps[:, None]
        parts = [(F.cross_entropy(l.flatten(0, 1).float(), answers[:, :ticks, i].flatten(), reduction='none') * moving.flatten()).sum() / moving.sum()
                 for i, l in enumerate(logits)]
        return stop_loss + sum(parts), [stop_loss.item()] + [p.item() for p in parts]

    @torch.no_grad()
    def sample(self, groups, n, temperature=1.0, greedy=False):
        """n trajectories per episode -> answers [B*n, MAX_STEPS, 3], steps [B*n] (episode-major order)."""
        context = self.context(groups).repeat_interleave(n, 0)
        batch, device = context.shape[0], context.device
        state, summary = self.core.start(context), self.summary(context.mean(1))
        previous = self._none(batch, device)
        answers = torch.zeros(batch, tokens.MAX_STEPS, 3, dtype=torch.long, device=device)
        steps = torch.full((batch,), tokens.MAX_STEPS, device=device)
        alive = torch.ones(batch, dtype=torch.bool, device=device)
        pose = torch.zeros(batch, 4, device=device)
        for t in range(tokens.MAX_STEPS):
            out, state = self.core(self._input(previous, t, summary, pose), state)
            p_stop = torch.sigmoid(self.stop(out).squeeze(-1).float())
            stops = (p_stop > 0.5) if greedy else (torch.rand_like(p_stop) < p_stop)
            steps = torch.where(alive & stops, torch.full_like(steps, t), steps)
            alive = alive & ~stops
            if not alive.any():
                break
            picks = [q(out).float().argmax(-1) if greedy else torch.multinomial(F.softmax(q(out).float() / temperature, -1), 1).squeeze(-1)
                     for q in self.questions]
            previous = torch.stack(picks, -1)
            answers[:, t] = previous
            pose = self._advance(pose, previous)
        return answers, steps
