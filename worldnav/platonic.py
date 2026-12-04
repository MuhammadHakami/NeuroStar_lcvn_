"""Post-deadline: what every model's state says, tick by tick, read in one shared text space
-> docs/platonic.json, platonic.png, platonic_<clip>.gif.

    python -m worldnav.platonic           # needs the analysis models of README section 8 in runs/

Method of Platonic Reasoning (github.com/galilai-group/platonic-reasoning): a frozen encoder, a text encoder trained
on text alone (their Platonic JEPA, galilai-group/platonic-jepa-wiki-bert-l) and ONE linear (ridge) map between the
two, fitted on a few pairs; the mapped vector is read as its nearest description. Here the frozen encoder is a head's
core: its state at tick t. A pair is (state at tick t along a recorded held-out path, the sentence that describes the
next second of that path). One map per model, 7 sentences, the same pairs for every model. No model is trained or
changed, and nothing here feeds a model.

The films show the two clips of worldnav.cores (per domain, the held-out clip on which the models' scores differ
most). The states read there are those along each model's own decision.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from worldnav import cores, decide, imagine, robust, scenarios
from worldnav.predict import DEVICE, load_run

JEPA = 'galilai-group/platonic-jepa-wiki-bert-l'
LOCAL = Path.home() / '.cache/worldnav/platonic-jepa'            # used if present (a plain copy of the repo's files)
GROUPS = {'baseline': ['c_gru'], 'biologically plausible': ['c_mir', 'c_kc', 'c_kcd', 'c_ctm', 'c_pctm', 'c_prnn']}
CODE = {'c_gru': 'G', 'c_mir': 'C', 'c_kc': 'K', 'c_kcd': 'D', 'c_ctm': 'T', 'c_pctm': 'P', 'c_prnn': 'H'}
SECOND, BEND = 4, np.deg2rad(15)                                # poses are 4 per second; a turn is 15 degrees within the second
TEXTS = ['The robot keeps moving and goes straight ahead.', 'The robot keeps moving and turns to the left.',
         'The robot keeps moving and turns to the right.', 'The robot goes straight ahead and comes to a stop within a second.',
         'The robot turns to the left and comes to a stop within a second.', 'The robot turns to the right and comes to a stop within a second.',
         'The robot has stopped and stays where it is.']
STOPPED = 6
PER_SENTENCE, FIT_EPISODES, GAMMA = 400, 1600, 1.0
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
phase_of = lambda label: np.minimum(np.asarray(label) // 3, 2)   # 0 keeps moving, 1 stops within a second, 2 stopped


def labels_of(path):
    """Poses [n, 3] -> per tick the index of the sentence that describes the next second."""
    n, out = len(path), np.full(len(path), STOPPED)
    for t in range(n - 1):
        left = n - 1 - t
        turn = (path[t + min(SECOND, left), 2] - path[t, 2] + np.pi) % (2 * np.pi) - np.pi
        out[t] = 3 * (left <= SECOND) + (1 if turn > BEND else 2 if turn < -BEND else 0)     # positive heading is to the left
    return out


def text_space():
    """-> the sentences' embeddings about their mean [7, d] and their unit directions."""
    from transformers import AutoModel, AutoTokenizer

    folder = LOCAL if (LOCAL / 'model.safetensors').exists() else JEPA
    tok, net = AutoTokenizer.from_pretrained(folder), AutoModel.from_pretrained(folder, add_pooling_layer=False).eval()
    with torch.no_grad():
        e = net(**tok(TEXTS, truncation=True, max_length=64, padding='max_length', return_tensors='pt')).last_hidden_state[:, 0].double().numpy()
    e = e - e.mean(0)
    return e, unit(e)


def ridge(Zk, Zq, E, gamma):
    """Linear-kernel ridge regression of E on Zk at Zq, shrinkage gamma times the mean eigenvalue
    (platonic_reasoning.reasoner.ridge of the Platonic Reasoning repository, MIT licence)."""
    return Zq @ primal(Zk, E, gamma)


def primal(Zk, E, gamma):
    """The same map as one matrix [state width, text width], so that the system is solved once per model."""
    K = Zk @ Zk.T / Zk.shape[1]
    return Zk.T @ np.linalg.solve(K + gamma * np.trace(K) / len(K) * np.eye(len(K)), E) / Zk.shape[1]


@torch.no_grad()
def recorded_states(model, catalog, context_of, records):
    """Teacher-forced along the recorded paths -> per record the core's state at every tick [poses, d]."""
    out = [None] * len(records)
    for name in robust.SPLITS:
        index = [c for c, r in enumerate(records) if r['split'] == name]
        context, split = context_of(name), imagine.split_of(name)
        for start in range(0, len(index), 256):
            part = index[start:start + 256]
            rows = np.array([records[c]['episode'] for c in part])
            ti = split.traj_index[rows]
            count = torch.as_tensor(split.length[ti], device=DEVICE)
            answers, _ = catalog.encode(torch.as_tensor(split.poses[ti], device=DEVICE), count)
            model(context.batch(torch.as_tensor(rows, device=DEVICE)), answers, count - 1)
            ticks = model._ticks.float().cpu().numpy()
            for j, c in enumerate(part):
                out[c] = ticks[j, :records[c]['true_count']]
    return out


@torch.no_grad()
def decided_states(model, catalog, context_of, clips):
    """The decisions of worldnav.imagine.decisions (same seed, same batches), with the core's state along each:
    per clip {'path' [poses, 3], 'state' [poses, d], 'p_stop' [poses]}."""
    torch.manual_seed(0)
    out = [None] * len(clips)
    for name in robust.SPLITS:
        index = [c for c, r in enumerate(clips) if r['split'] == name]
        context = context_of(name)
        for start in range(0, len(index), 96):
            part = index[start:start + 96]
            groups = context.batch(torch.as_tensor([clips[c]['episode'] for c in part], device=DEVICE))
            answers, steps = model.sample(groups, 64)
            poses, count = catalog.render(answers, steps)
            poses, count = poses.view(len(part), 64, *poses.shape[1:]), count.view(len(part), 64)
            best, n = decide.pick(poses, count, 'smooth')
            gap = (poses[..., :2] - best[:, None, :, :2]).abs().amax((2, 3)) + (count != n[:, None]) * 1e6
            pick, rows = gap.argmin(1), torch.arange(len(part), device=DEVICE)
            assert float(gap[rows, pick].max()) < 1e-3, 'the decision is not one of the sampled paths'
            stop, _ = model(groups, answers.view(len(part), 64, -1, 3)[rows, pick], steps.view(len(part), 64)[rows, pick])
            ticks, p = model._ticks.float().cpu().numpy(), torch.sigmoid(stop.float()).cpu().numpy()
            for j, c in enumerate(part):
                k = int(n[j])
                out[c] = {'path': best[j, :k].double().cpu().numpy(), 'state': ticks[j, :k], 'p_stop': p[j, :k]}
    return out


def balanced(truth, read):
    """Mean recall over the classes present."""
    return float(np.mean([(read[truth == c] == c).mean() for c in np.unique(truth)]))


def tape(d, x, y, w, labels, hue, upto):
    """One row of cells, a cell per tick up to `upto`: an arrow for the way the state says the robot goes, shaded where
    it says the stop comes within a second, a square where it says the robot has stopped."""
    S, font = scenarios.S, scenarios.font(9)
    tint = tuple(int(0.72 * 255 + 0.28 * int(hue[i:i + 2], 16)) for i in (1, 3, 5))
    for t, label in enumerate(labels[:upto + 1]):
        x0 = x + t * w
        if label == STOPPED:
            d.rectangle([(x0 + w / 2 - 4) * S, (y + 4) * S, (x0 + w / 2 + 4) * S, (y + 12) * S], fill=hue)
            continue
        if label >= 3:
            d.rectangle([x0 * S, y * S, (x0 + w - 1) * S, (y + 16) * S], fill=tint)
        d.text(((x0 + w / 2) * S, (y + 8) * S), '↑←→'[label % 3], font=font, fill=scenarios.INK, anchor='mm')


def film(name, r, truth, runs, extent_paths):
    """GIF. Left: the recorded frames and the shared text plane (every model's state mapped into it). Right: per model
    the path from above and the tape of what its state says, tick by tick, under the tape of the recorded path."""
    S, font, INK, MUTED, GRID = scenarios.S, scenarios.font, scenarios.INK, scenarios.MUTED, scenarios.GRID
    frames = scenarios.frames_of(r)
    text = textwrap.wrap(imagine.split_of(r['split']).instruction[r['episode']], 104)
    text = text[:2] if len(text) <= 2 else [text[0], text[1] + ' …']
    ticks = max([len(truth['labels'])] + [len(v['labels']) for v in runs.values()])
    x0, x1 = 334, 768
    w = min(16.0, (x1 - x0) / ticks)
    span = 1.15 * max(np.quantile(np.abs(np.concatenate([v['plane'] for v in runs.values()])), 0.9), 1.0)   # the few points beyond it are drawn at the edge
    box = (12, 300, 232, 520)
    to_px = lambda p: ((box[0] + box[2]) / 2 + np.clip(p[0] / span, -1, 1) * 102, (box[1] + box[3]) / 2 - np.clip(p[1] / span, -1, 1) * 102)
    out = []
    for t in list(range(ticks)) + [ticks - 1] * 14:
        im = Image.new('RGB', (780 * S, 612 * S), scenarios.SURFACE)
        d = ImageDraw.Draw(im)
        write = lambda xy, s, f, fill=INK, anchor='la': d.text((xy[0] * S, xy[1] * S), s, font=f, fill=fill, anchor=anchor)
        for j, row in enumerate(text):
            write((12, 8 + 17 * j), row, font(12))
        pic = frames[min(t, len(frames) - 1)]
        h = min(int(220 * pic.height / pic.width), 165)
        write((12, 52), f'recorded frame {min(t, len(frames) - 1)} (the models saw only frame 0)', font(9), MUTED)
        im.paste(pic.resize((220 * S, h * S), Image.BICUBIC), (12 * S, 68 * S))
        write((12, 244), f'tick {t}  ·  {t / SECOND:.2f} s', font(11, True))
        # the shared text plane
        write((12, 268), 'every state in the shared text space', font(10))
        write((12, 282), 'one linear map per model', font(9), MUTED)
        d.rectangle([box[0] * S, box[1] * S, box[2] * S, box[3] * S], outline=GRID, width=S)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        d.line([box[0] * S, cy * S, box[2] * S, cy * S], fill=GRID, width=S)
        d.line([cx * S, box[1] * S, cx * S, box[3] * S], fill=GRID, width=S)
        write((cx, box[1] + 3), 'says: stop', font(9), MUTED, 'ma')
        write((cx, box[3] - 3), 'says: keep moving', font(9), MUTED, 'md')
        write((box[0] + 4, cy - 3), 'left', font(9), MUTED, 'ld')
        write((box[2] - 4, cy - 3), 'right', font(9), MUTED, 'rd')
        px, py = to_px(truth['plane'][min(t, len(truth['plane']) - 1)])
        d.ellipse([(px - 8) * S, (py - 8) * S, (px + 8) * S, (py + 8) * S], outline=INK, width=2 * S)
        for run, v in runs.items():
            k = min(t, len(v['plane']) - 1)
            px, py = to_px(v['plane'][k])
            d.ellipse([(px - 4) * S, (py - 4) * S, (px + 4) * S, (py + 4) * S], fill=v['hue'], outline=scenarios.SURFACE, width=S)
            write((px + 6, py - 6), CODE[run], font(9))
        write((12, 526), 'ring: the recorded path at this tick', font(9), MUTED)
        write((12, 540), 'letters: the models, as named on the right', font(9), MUTED)
        # the recorded path, in words
        y = 52
        write((248, y), 'recorded path', font(10, True))
        tape(d, x0, y + 14, w, truth['labels'], INK, t)
        write((x0, y + 33), TEXTS[truth['labels'][min(t, len(truth['labels']) - 1)]], font(9), MUTED)
        stop_x = x0 + (len(truth['labels']) - 1) * w + w / 2
        d.line([stop_x * S, (y + 12) * S, stop_x * S, 580 * S], fill=GRID, width=S)
        write((stop_x, y), 'recorded stop', font(9), MUTED, 'ma')
        y += 50
        for group, members in GROUPS.items():
            write((248, y), group.upper(), font(9, True), MUTED)
            d.line([248 * S, (y + 14) * S, x1 * S, (y + 14) * S], fill=GRID, width=S)
            y += 18
            for run in members:
                v = runs[run]
                scenarios.birdseye(d, (248, y, 324, y + 56), {'recorded': r['truth'], run: v['path']}, {'recorded': INK, run: v['hue']}, t, extent=extent_paths, small=True)
                late = (len(v['path']) - r['true_count']) / SECOND
                write((x0, y), f"{cores.SHORT[run]} ({CODE[run]})", font(10))
                write((x1, y), f"score {100 * v['score']:.0f}  ·  " + ('stops on time' if late == 0 else f"stops {abs(late):.2g} s {'late' if late > 0 else 'early'}"), font(9), MUTED, 'ra')
                d.rectangle([x0 * S, (y + 14) * S, (x0 + 60) * S, (y + 16) * S], fill=v['hue'])
                tape(d, x0, y + 19, w, v['labels'], v['hue'], t)
                if t >= len(v['labels']) - 1:                                   # the model's own stop
                    end = x0 + len(v['labels']) * w
                    d.line([end * S, (y + 17) * S, end * S, (y + 37) * S], fill=v['hue'], width=2 * S)
                write((x0, y + 38), TEXTS[v['labels'][min(t, len(v['labels']) - 1)]], font(9), MUTED)
                y += 62
        write((12, 590), 'tapes:  ↑ ← →  what the state says about the next second   ·   shaded: it says the stop comes within a second   ·   ■ it says stopped   ·   bar: the model stops', font(9), MUTED)
        out.append(im.resize((780, 612), Image.LANCZOS).quantize(colors=255, method=Image.FASTOCTREE, dither=Image.NONE))
    out[0].save(scenarios.OUT / f'{name}.gif', save_all=True, append_images=out[1:], duration=260, loop=0, optimize=True)


def main():
    runs = [run for members in GROUPS.values() for run in members]
    E, dirs = text_space()
    # the plane of the films: the two directions of the text space that best separate right from left, and stop from go
    axes = unit((np.linalg.pinv(dirs) @ np.array([[0, -1, 1, 0, -1, 1, 0], [-1, -1, -1, 1, 1, 1, 1]], float).T).T)
    axes = axes / np.abs(dirs @ axes.T).max(0)[:, None]               # the farthest sentence sits at 1 on each axis
    records, clips = cores.held_out_records(), cores.held_out_clips()
    shown = {(r['split'], r['episode']) for r in clips}
    rng = np.random.default_rng(0)
    rest = [r for r in records if (r['split'], r['episode']) not in shown]
    fit = [rest[i] for i in sorted(rng.choice(len(rest), FIT_EPISODES, replace=False))]
    fit_labels = np.concatenate([labels_of(r['truth']) for r in fit])
    pairs = np.sort(np.concatenate([rng.choice(np.flatnonzero(fit_labels == c), PER_SENTENCE, replace=False) for c in range(len(TEXTS))]))
    truth_labels = [labels_of(r['truth']) for r in clips]
    flat_truth = np.concatenate(truth_labels)
    picked = json.loads((scenarios.OUT / 'cores_clips.json').read_text())['films']
    film_of = {domain: next(c for c, r in enumerate(clips) if r['id'] == v['id']) for domain, v in picked.items()}
    result = {'text encoder': JEPA, 'sentences': TEXTS, 'cosine of the left and right sentences in the text space': [float(dirs[1] @ dirs[2]), float(dirs[4] @ dirs[5])],
               'pairs per sentence': PER_SENTENCE, 'episodes the pairs come from': FIT_EPISODES,
              'clips': len(clips), 'ticks read': int(len(flat_truth)), 'groups': GROUPS, 'models': {}, 'films': {}}
    films = {domain: {} for domain in film_of}
    for run in runs:
        model, catalog, context_of = load_run(run)
        Zk = np.concatenate(recorded_states(model, catalog, context_of, fit)).astype(np.float64)[pairs]
        mu, sd = Zk.mean(0), Zk.std(0) + 1e-6
        Zk = (Zk - mu) / sd
        weights = primal(Zk, E[fit_labels[pairs]], GAMMA)
        read = lambda state: unit((state.astype(np.float64) - mu) / sd @ weights)
        on_recorded = (read(np.concatenate(recorded_states(model, catalog, context_of, clips))) @ dirs.T).argmax(1)
        own = decided_states(model, catalog, context_of, clips)
        z = [read(o['state']) for o in own]
        own_labels = [(v @ dirs.T).argmax(1) for v in z]
        moving = flat_truth != STOPPED
        late = np.array([(len(o['path']) - r['true_count']) / SECOND for o, r in zip(own, clips)])
        ahead = [phase_of(l[-3]) > 0 for l in own_labels if len(l) >= 6]          # 0.5 s before the model's own stop
        early = np.concatenate([phase_of(l[:-1 - SECOND]) > 0 for l in own_labels])    # ticks more than a second before it
        score = np.array([imagine.scores_of(r, [o['path']])[0] for r, o in zip(clips, own)])
        result['models'][run] = {
            'label': cores.SHORT[run], 'group': next(g for g, m in GROUPS.items() if run in m),
            'sentence read correctly': 100 * balanced(flat_truth, on_recorded),
            'which way read correctly': 100 * balanced(flat_truth[moving] % 3, on_recorded[moving] % 3),
            'when it stops read correctly': 100 * balanced(phase_of(flat_truth), phase_of(on_recorded)),
            'own stop said 0.5 s ahead': 100 * float(np.mean(ahead)), 'stop said more than 1 s too soon': 100 * float(early.mean()),
            'stop error (s), mean': float(late.mean()), 'stop error (s), mean absolute': float(np.abs(late).mean()),
            'score over the clips': 100 * float(score.mean())}
        print(run, {k.split(' read')[0][:22]: round(v, 1) for k, v in result['models'][run].items() if isinstance(v, float)}, flush=True)
        for domain, c in film_of.items():
            films[domain][run] = {'path': own[c]['path'], 'labels': own_labels[c], 'plane': z[c] @ axes.T, 'score': float(score[c]),
                                  'hue': cores.HUE.get(run, cores.PLASTIC)}
        del model
        torch.cuda.empty_cache()
    for domain, c in film_of.items():
        r = clips[c]
        truth = {'labels': truth_labels[c], 'plane': dirs[truth_labels[c]] @ axes.T}
        film(f'platonic_{domain}', r, truth, films[domain], [v['path'] for v in films[domain].values()] + [r['truth']])
        result['films'][domain] = {'id': r['id'], 'source': r['source'], 'recorded': ''.join('SLR'[l % 3] if l < 3 else 'slr'[l % 3] if l < 6 else '#' for l in truth_labels[c]),
                                   **{run: {'score': 100 * v['score'], 'poses': len(v['path']),
                                            'read': ''.join('SLR'[l % 3] if l < 3 else 'slr'[l % 3] if l < 6 else '#' for l in v['labels'])} for run, v in films[domain].items()}}
        print(domain, json.dumps(result['films'][domain])[:1500], flush=True)
    (scenarios.OUT / 'platonic.json').write_text(json.dumps(result, indent=1))
    figure(result)


def figure(result):
    """docs/platonic.png: how much of the next second one linear map reads from each model's state."""
    runs = list(result['models'])
    scenarios.bars('platonic', "What one linear map reads from each model's state (balanced accuracy, %)",
                   [f"{result['models'][r]['label']} ({result['models'][r]['group']})" for r in runs],
                   {'which way (3 choices, chance 33)': [result['models'][r]['which way read correctly'] for r in runs],
                    'when it stops (3 choices, chance 33)': [result['models'][r]['when it stops read correctly'] for r in runs]},
                   f"{result['clips']} held-out clips, {result['ticks read']} ticks along the recorded paths; maps fitted on {len(result['sentences']) * result['pairs per sentence']} pairs from other held-out clips.",
                   top=100, hues=['#257de0', '#b8860b'])


if __name__ == '__main__':
    main()
