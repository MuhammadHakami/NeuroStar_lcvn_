"""Post-deadline analysis: the vision-language-action geometry of the decision head (Rosetta geometry).

Protocol adapted from our WACV 2027 paper "Same States, Different Choices" (github.com/MuhammadHakami/human_rat_choices,
scripts/v4n_rosetta_matched_*): every modality describes the SAME moment, here the start of a held-out episode,
and two modalities are close when linear CKA between them is high (distance = 1 - CKA).

    python -m worldnav.rosetta --cmm c_mir --gru c_gru --aug c_aug     # -> worldnav/docs/rosetta.json, rosetta*.png

  image    DINOv2-large class token of frame 0            text     BGE-large embedding of the instruction
  hidden   the core's output at tick 0: the head's state after reading the picture and the instruction and
           before it has moved (it has seen no action), for the CMM core and for the GRU control
  action   the recorded path: positions at 8 equal fractions of its ticks, its length and its number of poses

(A) debiased linear CKA between all pairs, computed inside each source and averaged over the five sources, so that
    "which robot is this" cannot produce the geometry;
(B) ridge probes, trajectories held out: what of the action can be read from each modality: the move (position
    after 1 s) and the route (end point, length, number of poses);
(C) robustness: how much of the hidden geometry survives a corrupted picture (CKA between the clean and the
    corrupted hidden state), for the CMM, the GRU and the CMM trained with corrupted pictures.

Held-out set: every third val_seen trajectory and TartanDrive fold 0 (as worldnav.robust). Nothing is trained.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from PIL import Image, ImageDraw

from worldnav import data, features, robust, scenarios
from worldnav.predict import DEVICE, load_run

IMAGE_GROUP, TEXT_GROUP = 1, 7           # in inputs.load: DINOv2 class token, BGE class token
CORRUPTIONS = ('Gaussian noise (sigma 25)', 'JPEG quality 10', 'Gaussian blur (sigma 2 px)')
TARGETS = {'the move (position after 1 s)': slice(0, 2), 'end point': slice(2, 4), 'path length': slice(4, 5), 'number of poses (when to stop)': slice(5, 6)}
LAMBDAS = (10.0, 100.0, 1000.0, 10000.0)


def cka(x, y):
    """Debiased linear CKA (unbiased HSIC, Song et al. 2012; Nguyen et al. 2021) of two [n, d] descriptions of the same n moments."""
    def gram(z):
        z = z.double() - z.double().mean(0)
        k = z @ z.T
        return k - torch.diag(torch.diag(k))
    def hsic(k, l):
        n = len(k)
        return ((k * l).sum() + k.sum() * l.sum() / ((n - 1) * (n - 2)) - 2 * (k.sum(0) * l.sum(0)).sum() / (n - 2)) / (n * (n - 3))
    k, l = gram(x), gram(y)
    return float(hsic(k, l) / (hsic(k, k) * hsic(l, l)).sqrt())


def action_of(poses, count):
    """Recorded paths [n, 65, 3], pose counts [n] -> ([n, 18] route description, [n, 6] probe targets)."""
    n = len(count)
    at = lambda frac: poses[np.arange(n), np.round(frac * (count - 1)).astype(int), :2]
    length = np.linalg.norm(np.diff(poses[:, :, :2], axis=1), axis=2)
    length = np.array([length[i, :count[i] - 1].sum() for i in range(n)])
    route = np.concatenate([at(f) for f in np.linspace(0.125, 1, 8)] + [length[:, None], count[:, None]], 1)
    move = poses[np.arange(n), np.minimum(4, count - 1), :2]
    return route, np.concatenate([move, at(1.0), length[:, None], count[:, None]], 1)


@torch.no_grad()
def hidden_of(model, context, rows):
    """The core's output at tick 0 for episodes `rows` [n, d]: nothing has been answered yet."""
    out = []
    for start in range(0, len(rows), 512):
        r = torch.as_tensor(rows[start:start + 512], device=DEVICE)
        model(context.batch(r), torch.zeros(len(r), 1, 3, dtype=torch.long, device=DEVICE), torch.zeros(len(r), dtype=torch.long, device=DEVICE))
        out.append(model._ticks[:, 0].float())
    return torch.cat(out)


def collect(models, sets):
    """-> per-episode modalities over the held-out sets, from the pictures `features` serves right now."""
    out = {}
    for name, (split, rows) in sets.items():
        context = next(iter(models.values()))[2](name)                    # every analysis run reads the same frozen-encoder inputs
        groups = context.batch(torch.as_tensor(rows, device=DEVICE))
        part = {'image': groups[IMAGE_GROUP][:, 0].float(), 'text': groups[TEXT_GROUP][:, 0].float(),
                **{run: hidden_of(model, context, rows) for run, (model, _, _) in models.items()}}
        for key, value in part.items():
            out.setdefault(key, []).append(value)
    return {key: torch.cat(value) for key, value in out.items()}


def ridge_r2(x, y, groups, seed=0):
    """Mean R^2 over the columns of y of a ridge map from x, 5 folds that keep a trajectory together; the penalty is
    chosen inside each training fold on a fifth of its trajectories."""
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    fold = dict(zip(ids, rng.permutation(len(ids)) % 5))
    fold = torch.as_tensor([fold[g] for g in groups], device=x.device)

    def fit(xa, ya, xb, lam):
        mean, std, centre = xa.mean(0), xa.std(0) + 1e-6, ya.mean(0)
        a, b = (xa - mean) / std, (xb - mean) / std
        w = torch.linalg.solve(a @ a.T + lam * torch.eye(len(a), device=a.device, dtype=a.dtype), ya - centre)     # dual form: n < d
        return b @ (a.T @ w) + centre

    x, y = x.double(), y.double()
    predicted = torch.zeros_like(y)
    for k in range(5):
        train, test = fold != k, fold == k
        inner = (fold == (k + 1) % 5)[train]
        xa, ya = x[train], y[train]
        error = [((fit(xa[~inner], ya[~inner], xa[inner], lam) - ya[inner]) ** 2).mean().item() for lam in LAMBDAS]
        predicted[test] = fit(xa, ya, x[test], LAMBDAS[int(np.argmin(error))])
    return float((1 - ((predicted - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)).mean())


def matrix(name, title, labels, values, note):
    """A square table of CKA values -> docs/<name>.png (one hue, light to dark)."""
    S, font, cell, left, top = scenarios.S, scenarios.font, 88, 150, 96
    w, h = max(left + cell * len(labels) + 24, 780), top + cell * len(labels) + 40
    im = Image.new('RGB', (w * S, h * S), scenarios.SURFACE)
    d = ImageDraw.Draw(im)
    d.text((16 * S, 12 * S), title, font=font(13, True), fill=scenarios.INK)
    shade = lambda v: tuple(int(round(a + (b - a) * min(max(v, 0.0), 1.0))) for a, b in zip((240, 246, 253), (20, 78, 150)))
    for i, row in enumerate(labels):
        d.text((16 * S, (top + cell * i + cell / 2 - 8) * S), row, font=font(11), fill=scenarios.INK)
        d.text(((left + cell * i + cell / 2) * S, (top - 14) * S), row, font=font(11), fill=scenarios.INK, anchor='mm')
        for j in range(len(labels)):
            x, y = left + cell * j, top + cell * i
            d.rectangle([(x + 1) * S, (y + 1) * S, (x + cell - 1) * S, (y + cell - 1) * S], fill=shade(values[i][j]))
            d.text(((x + cell / 2) * S, (y + cell / 2) * S), f'{values[i][j]:.2f}', font=font(12, i != j), anchor='mm',
                   fill=scenarios.SURFACE if values[i][j] > 0.55 else scenarios.INK)
    d.text((16 * S, (h - 26) * S), note, font=font(10), fill=scenarios.MUTED)
    im.resize((w, h), Image.LANCZOS).save(scenarios.OUT / f'{name}.png')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cmm', default='c_mir')
    p.add_argument('--gru', default='c_gru')
    p.add_argument('--aug', default='c_aug', help='the CMM head trained with corrupted pictures')
    p.add_argument('--extra', nargs='*', default=[], help='more runs for the hidden-state numbers of docs/rosetta.json (same inputs as the others)')
    args = p.parse_args()
    names = {args.cmm: 'hidden (CMM)', args.gru: 'hidden (GRU)', args.aug: 'hidden (CMM, corrupted-picture training)', **{run: run for run in args.extra}}
    sets = robust.held_out()
    models = {run: load_run(run) for run in names}
    source = np.concatenate([split.source[split.traj_index[rows]] for split, rows in sets.values()])
    trajectory = np.concatenate([1_000_000 * i + split.traj_index[rows] for i, (split, rows) in enumerate(sets.values())])
    route, targets = (np.concatenate(x) for x in zip(*(action_of(split.poses[split.traj_index[rows]], split.length[split.traj_index[rows]]) for split, rows in sets.values())))
    clean = collect(models, sets)
    clean['action'] = torch.as_tensor(route, device=DEVICE)
    targets = torch.as_tensor(targets, device=DEVICE)
    inside = [torch.as_tensor(np.flatnonzero(source == s), device=DEVICE) for s in range(len(data.SOURCES))]
    mean_cka = lambda a, b: float(np.mean([cka(a[rows], b[rows]) for rows in inside]))
    standard = lambda z: (z - z.mean(0)) / (z.std(0) + 1e-6)

    # (A) the geometry
    order = ['image', 'text', args.cmm, args.gru, 'action']
    label = {'image': 'image', 'text': 'text', 'action': 'action', args.cmm: 'hidden (CMM)', args.gru: 'hidden (GRU)'}
    for key in ('action',):
        for rows in inside:                                                # the route in each source's own units
            clean[key][rows] = standard(clean[key][rows])
    geometry = {label[a]: {label[b]: mean_cka(clean[a], clean[b]) for b in order} for a in order}
    g = torch.Generator(device=DEVICE).manual_seed(0)
    null = float(np.mean([np.mean([cka(clean['image'][rows], clean['action'][rows][torch.randperm(len(rows), generator=g, device=DEVICE)]) for rows in inside]) for _ in range(20)]))
    for a in order:
        print(f'{label[a]:14s} ' + '  '.join(f'{label[b]} {geometry[label[a]][label[b]]:.3f}' for b in order), flush=True)
    print(f'shuffled rows (image, action): {null:.3f}', flush=True)

    # (B) what of the action each modality carries
    inputs_ = {'image': clean['image'], 'text': clean['text'], 'image + text': torch.cat([standard(clean['image']), standard(clean['text'])], 1),
               'hidden (CMM)': clean[args.cmm], 'hidden (GRU)': clean[args.gru]}
    probes = {}
    for name, x in inputs_.items():
        probes[name] = {t: float(np.mean([ridge_r2(x[rows], targets[rows][:, cols], trajectory[rows.cpu().numpy()]) for rows in inside])) for t, cols in TARGETS.items()}
        print(f'{name:14s} ' + '  '.join(f'{t} R2 {v:.3f}' for t, v in probes[name].items()), flush=True)

    # (C) what a corrupted picture does to the hidden geometry
    kept = {}
    pictures = {'pixels': {s: features.pixels(s) for s in robust.SPLITS}, 'texts': {s: features.texts(s) for s in robust.SPLITS}}
    for condition in CORRUPTIONS:
        with robust.corrupted('picture', robust.PICTURE[condition], pictures):
            dirty = collect(models, sets)
        kept[condition] = {run: {'same as clean': mean_cka(clean[run], dirty[run]), 'to action': mean_cka(dirty[run], clean['action'])} for run in names}
        kept[condition]['image'] = {'same as clean': mean_cka(clean['image'], dirty['image']), 'to action': mean_cka(dirty['image'], clean['action'])}
        print(f'{condition:28s} ' + '  '.join(f"{k} kept {v['same as clean']:.3f} to action {v['to action']:.3f}" for k, v in kept[condition].items()), flush=True)

    result = {'runs': names, 'episodes': int(len(source)), 'episodes per source': {s: int((source == i).sum()) for i, s in enumerate(data.SOURCES)},
              'cka': geometry, 'cka of shuffled rows (image, action)': null, 'probe R2': probes, 'under corrupted pictures': kept,
              'clean hidden to action': {run: mean_cka(clean[run], clean['action']) for run in names}}
    (scenarios.OUT / 'rosetta.json').write_text(json.dumps(result, indent=1))
    figures(result)


def figures(result):
    labels = list(result['cka'])
    matrix('rosetta', 'Rosetta geometry of the head: linear CKA between the modalities of the same moment', labels,
           [[result['cka'][a][b] for b in labels] for a in labels],
           f"Held-out episodes ({result['episodes']}), debiased CKA inside each source, mean of five sources. 1 = same geometry, 0 = unrelated.")
    probes = result['probe R2']
    targets = list(next(iter(probes.values())))
    scenarios.bars('rosetta_probe', 'What of the recorded action can be read from each modality (ridge probe, R² on held-out trajectories)', targets,
                   {name: [max(values[t], 0.0) for t in targets] for name, values in probes.items()},
                   'R² inside each source, mean of the five sources; negative values are drawn as 0.', top=1.0,
                   hues=['#a8a8a8', '#c2428a', '#b8860b', scenarios.COLOR['CMM'], scenarios.COLOR['GRU']], fmt='{:.2f}')
    kept = result['under corrupted pictures']
    runs = [k for k in next(iter(kept.values())) if k != 'image'][:3]
    short = {runs[0]: 'CMM core', runs[1]: 'GRU control', runs[2]: 'CMM core trained with corrupted pictures'}
    scenarios.bars('rosetta_robust', 'How much of the hidden geometry survives a corrupted picture (CKA with the clean hidden state)', list(kept),
                   {short[run]: [kept[c][run]['same as clean'] for c in kept] for run in runs},
                   '1 = the corrupted picture leaves the geometry of the head\'s state unchanged.', top=1.0,
                   hues=[scenarios.COLOR['CMM'], scenarios.COLOR['GRU'], '#1a9f77'], fmt='{:.2f}')


if __name__ == '__main__':
    main()
