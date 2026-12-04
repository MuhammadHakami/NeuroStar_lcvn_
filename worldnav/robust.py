"""Input-perturbation robustness on held-out clips: how much score survives a corrupted picture or instruction?

Every condition re-encodes the held-out pictures (or instructions) after the corruption, runs the frozen
encoders and the trained head on them, and scores the decision exactly. Nothing is retrained.

    python -m worldnav.robust --runs c_mir c_gru        # -> worldnav/docs/robustness.json and a table

Held-out set: every third val_seen trajectory (all its instruction styles) and TartanDrive fold 0.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from worldnav import data, decide, features, metric, train
from worldnav.predict import DEVICE, load_run

OUT = Path(__file__).parent / 'docs'
LABEL = {'c_mir': 'CMM core (the submitted kind)', 'c_gru': 'GRU control', 'c_aug': 'CMM + corrupted-picture training',
         'c_kc': 'CMM + Kenyon code', 'c_kcd': 'CMM + Kenyon code + active dendrites',
         'c_ctm': 'CTM (plastic-rnns)', 'c_pctm': 'Plastic CTM (plastic-rnns)', 'c_prnn': 'Plastic RNN, Hebbian (plastic-rnns)', 'c_stpn': 'STPN (plastic-rnns)'}
SPLITS = ('val_seen', 'val_unseen')


def chunked(fn):
    """Apply a float-picture function [n, 3, H, W] in 0..255 on the GPU, 512 pictures at a time."""
    def run(px):
        g = torch.Generator(device=DEVICE).manual_seed(0)
        return torch.cat([fn(px[i:i + 512].to(DEVICE).float(), g).round().clamp(0, 255).byte().cpu() for i in range(0, len(px), 512)])
    return run


def blur(x, _, sigma=2.0):
    r = int(3 * sigma)
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device).float() ** 2 / (2 * sigma ** 2)); k = (k / k.sum())
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='replicate'), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode='replicate'), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)


def occlude(x, g):
    """A black block of a quarter of the picture at a random place."""
    h, w = x.shape[2] // 2, x.shape[3] // 2
    top = torch.randint(0, x.shape[2] - h + 1, (len(x),), generator=g, device=x.device)
    left = torch.randint(0, x.shape[3] - w + 1, (len(x),), generator=g, device=x.device)
    rows, cols = torch.arange(x.shape[2], device=x.device), torch.arange(x.shape[3], device=x.device)
    mask = ((rows >= top[:, None]) & (rows < top[:, None] + h))[:, :, None] & ((cols >= left[:, None]) & (cols < left[:, None] + w))[:, None, :]
    return x * ~mask[:, None]


def jpeg(px, quality=10):
    out = []
    for p in px:
        buffer = io.BytesIO()
        Image.fromarray(p.permute(1, 2, 0).numpy()).save(buffer, 'JPEG', quality=quality)
        out.append(torch.from_numpy(np.asarray(Image.open(buffer).convert('RGB')).copy()).permute(2, 0, 1))
    return torch.stack(out)


def shift(x, _, share=0.1):
    """The camera pointing 10% of the width to the left: content moves right, the edge is repeated."""
    d = int(x.shape[3] * share)
    return F.pad(x, (d, 0, 0, 0), mode='replicate')[..., :x.shape[3]]


def words(fn):
    def run(sentences):
        rng = np.random.default_rng(0)
        return [' '.join(fn(s.split(), rng)) or '.' for s in sentences]
    return run


def typo(tokens, rng):
    out = []
    for w in tokens:
        if len(w) >= 4 and rng.random() < 0.2:
            i = rng.integers(1, len(w) - 2)
            w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
        out.append(w)
    return out


PICTURE = {
    'darker (x0.5)': chunked(lambda x, g: x * 0.5),
    'brighter (x1.5)': chunked(lambda x, g: x * 1.5),
    'grayscale': chunked(lambda x, g: x.mean(1, keepdim=True).expand_as(x)),
    'Gaussian blur (sigma 2 px)': chunked(blur),
    'Gaussian noise (sigma 25)': chunked(lambda x, g: x + 25 * torch.randn(x.shape, generator=g, device=x.device)),
    'JPEG quality 10': jpeg,
    'camera shifted 10% sideways': chunked(shift),
    'quarter of the picture blacked out': chunked(occlude),
}
TEXT = {
    'typos in 20% of the words': words(typo),
    '30% of the words dropped': words(lambda t, rng: [w for w in t if rng.random() >= 0.3]),
    'no instruction': lambda sentences: ['.' for _ in sentences],
    "another episode's instruction": lambda sentences: [sentences[i] for i in np.random.default_rng(0).permutation(len(sentences))],
    'left and right swapped': lambda sentences: [features.mirror_text(s) for s in sentences],
}


def mixed(px, seed=0):
    """Training-time corruption: every picture gets Gaussian noise (sigma 5..40), JPEG (quality 5..40) or blur (sigma 1, 2 or 3)."""
    rng, g, out = np.random.default_rng(seed), torch.Generator().manual_seed(seed), px.clone()
    kind = rng.integers(0, 5, len(px))                             # 0, 1: noise   2, 3: JPEG   4: blur
    rows = np.flatnonzero(kind < 2)
    sigma = torch.from_numpy(rng.uniform(5, 40, len(rows))).float().view(-1, 1, 1, 1)
    out[rows] = (px[rows].float() + sigma * torch.randn(px[rows].shape, generator=g)).round().clamp(0, 255).byte()
    rows = np.flatnonzero((kind == 2) | (kind == 3))
    out[rows] = torch.cat([jpeg(px[i:i + 1], int(q)) for i, q in zip(rows, rng.integers(5, 41, len(rows)))])
    strength = rng.integers(1, 4, len(px))
    for s in (1, 2, 3):
        rows = np.flatnonzero((kind == 4) & (strength == s))
        out[rows] = chunked(lambda x, _, s=s: blur(x, _, float(s)))(px[rows])
    return out


def augmented_load(split, grid=4, mirror=False):
    """`inputs.load` on pictures corrupted by `mixed` (the instruction is untouched); encodings are cached in data/cache/augment."""
    from worldnav import inputs
    home, folder = features.CACHE, features.CACHE / 'augment'
    folder.mkdir(exist_ok=True)
    for f in list(home.glob('text_*')) + list(home.glob('pixels_*')):
        if not (folder / f.name).exists():
            (folder / f.name).symlink_to(f.resolve())
    clean = features.pixels
    features.CACHE, features.pixels = folder, lambda s: mixed(clean(s))
    try:
        return inputs.load(split, grid, mirror)
    finally:
        features.CACHE, features.pixels = home, clean


@contextmanager
def corrupted(kind, fn, clean):
    """Make `features` see corrupted pictures or instructions, with its cache pointed at a scratch folder."""
    scratch = features.CACHE / f'robust_scratch_{os.getpid()}'      # per process: two analyses may run at once
    shutil.rmtree(scratch, ignore_errors=True); scratch.mkdir(parents=True)
    for f in features.CACHE.glob(('text_' if kind == 'picture' else 'image_') + '*'):      # the untouched modality
        (scratch / f.name).symlink_to(f.resolve())
    saved = (features.CACHE, features.pixels, features.texts)
    features.CACHE = scratch
    if kind == 'picture':
        features.pixels = lambda split: fn(clean['pixels'][split])
    else:
        features.texts = lambda split: fn(clean['texts'][split])
    try:
        yield
    finally:
        features.CACHE, features.pixels, features.texts = saved
        shutil.rmtree(scratch, ignore_errors=True)


def held_out():
    seen, unseen = data.load('val_seen'), data.load('val_unseen')
    return {'val_seen': (seen, np.flatnonzero(seen.traj_index % 3 == 0)),
            'val_unseen': (unseen, np.flatnonzero(data.folds(unseen, 5)[unseen.traj_index] == 0))}


@torch.no_grad()
def score(model, catalog, context_of, sets, n=32):
    """-> (test estimate, in-domain score, TartanDrive score, end bearings of the decisions in degrees)."""
    torch.manual_seed(0)
    out, bearing = {}, []
    for name, (split, rows) in sets.items():
        context = context_of(name)
        chosen, count = [], []
        for start in range(0, len(rows), 192):
            r = torch.as_tensor(rows[start:start + 192], device=DEVICE)
            p, c = decide.pick(*decide.candidates(model, catalog, context.batch(r), n), 'smooth')
            chosen.append(p.cpu()); count.append(c.cpu())
        chosen, count = torch.cat(chosen).double().numpy(), torch.cat(count).numpy()
        ti = split.traj_index[rows]
        out[name] = 100 * metric.score_pairs(chosen, count, split.poses[ti], split.length[ti])[:, 0].mean()
        end = chosen[np.arange(len(count)), count - 1]
        bearing.append(np.degrees(np.arctan2(end[:, 1], end[:, 0])))
    estimate = (1 - train.TEST_SHARE_TARTAN) * out['val_seen'] + train.TEST_SHARE_TARTAN * out['val_unseen']
    return estimate, out['val_seen'], out['val_unseen'], np.concatenate(bearing)


def figure(table, name='robustness'):
    """docs/<name>.png: held-out estimate of the first three runs under every condition."""
    from worldnav import scenarios
    runs, names = list(table)[:3], list(next(iter(table.values())))
    legend = {'c_mir': 'CMM core', 'c_gru': 'GRU control', 'c_aug': 'CMM core trained with corrupted pictures',
              'c_kc': 'CMM core reading a Kenyon code', 'c_kcd': 'Kenyon code with active dendrites'}
    hue = {'c_mir': scenarios.COLOR['CMM'], 'c_gru': scenarios.COLOR['GRU'], 'c_aug': '#1a9f77', 'c_kc': '#c2428a', 'c_kcd': '#b8860b'}   # a colour stays with its model
    scenarios.bars(name, 'Held-out estimate when the picture or the instruction is corrupted (nothing retrained)', names,
                   {legend.get(run, run): [table[run][n]['estimate'] for n in names] for run in runs},
                   'Every third val_seen trajectory + TartanDrive fold 0, 32 samples per episode, one seed.', top=70, hues=[hue[run] for run in runs])


def compare():
    """docs/cores.json and cores.png: every analysis model of docs/robustness*.json side by side (clean, noise, JPEG, blur),
    with the Rosetta numbers of docs/rosetta.json where it has them."""
    from worldnav import scenarios
    runs = {}
    for path in [OUT / 'robustness.json'] + sorted(OUT.glob('robustness_*.json')):
        for run, table in json.loads(path.read_text()).items():
            runs.setdefault(run, table)
    rosetta = json.loads((OUT / 'rosetta.json').read_text()) if (OUT / 'rosetta.json').exists() else {}
    columns = {'clean': 'clean', 'noise σ 25': 'Gaussian noise (sigma 25)', 'JPEG quality 10': 'JPEG quality 10', 'blur σ 2': 'Gaussian blur (sigma 2 px)',
               'left/right swapped': 'left and right swapped'}
    order = [run for run in LABEL if run in runs]
    out = {}
    for run in order:
        t = runs[run]
        out[run] = {'label': LABEL[run], 'in-domain': t['clean']['in_domain'], 'TartanDrive': t['clean']['tartan'], **{c: t[name]['estimate'] for c, name in columns.items()},
                    'hidden to action CKA': rosetta.get('clean hidden to action', {}).get(run),
                    'geometry kept under noise': rosetta.get('under corrupted pictures', {}).get('Gaussian noise (sigma 25)', {}).get(run, {}).get('same as clean')}
        print(f"| {LABEL[run]} | " + ' | '.join('' if v is None else f'{v:.2f}' for k, v in out[run].items() if k != 'label') + ' |')
    (OUT / 'cores.json').write_text(json.dumps(out, indent=1))
    scenarios.bars('cores', 'Every core and neck variant under the same recipe: held-out estimate, clean and with a corrupted picture', [LABEL[r] for r in order],
                   {c: [out[r][c] for r in order] for c in ('clean', 'noise σ 25', 'JPEG quality 10')},
                   'Every third val_seen trajectory + TartanDrive fold 0, 32 samples per episode, one seed per model, no retrieval.', top=70,
                   hues=['#191919', '#257de0', '#b8860b'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', default=['c_mir', 'c_gru'])
    p.add_argument('--out', default='robustness', help='name of the json and png written to docs/')
    p.add_argument('--only', nargs='*', default=None, help='run only the conditions whose name contains one of these words')
    p.add_argument('--compare', action='store_true', help='collect every docs/robustness*.json into docs/cores.json and cores.png')
    p.add_argument('--figure-only', action='store_true', help='redraw docs/robustness.png from docs/robustness.json')
    args = p.parse_args()
    if args.compare:
        return compare()
    if args.figure_only:
        return figure(json.loads((OUT / f'{args.out}.json').read_text()), args.out)
    sets = held_out()
    clean = {'pixels': {s: features.pixels(s) for s in SPLITS}, 'texts': {s: features.texts(s) for s in SPLITS}}
    models = {run: load_run(run) for run in args.runs}
    table = {run: {} for run in args.runs}
    base = {}
    for run, loaded in models.items():
        *numbers, base[run] = score(*loaded, sets)
        table[run]['clean'] = dict(zip(('estimate', 'in_domain', 'tartan'), numbers))
    for kind, conditions in (('picture', PICTURE), ('instruction', TEXT)):
        for name, fn in conditions.items():
            if args.only is not None and not any(word in name for word in args.only):
                continue
            with corrupted(kind, fn, clean):
                for run, loaded in models.items():
                    *numbers, bearing = score(*loaded, sets)
                    table[run][name] = dict(zip(('estimate', 'in_domain', 'tartan'), numbers))
                    if name == 'left and right swapped':          # of the decisions that turned, how many changed side
                        turned = np.abs(base[run]) > 15
                        table[run][name]['turns_that_changed_side'] = float(np.mean(np.sign(bearing[turned]) != np.sign(base[run][turned])))
            print(f'{kind:11s} {name:36s} ' + ' | '.join(f"{run} {table[run][name]['estimate']:.2f} ({table[run][name]['estimate'] - table[run]['clean']['estimate']:+.2f})"
                                                           for run in args.runs), flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / f'{args.out}.json').write_text(json.dumps(table, indent=1))
    if args.only is None:
        figure(table, args.out)
    print('clean       ' + ' | '.join(f"{run} {table[run]['clean']['estimate']:.2f}" for run in args.runs))


if __name__ == '__main__':
    main()
