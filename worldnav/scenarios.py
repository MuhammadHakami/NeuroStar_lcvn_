"""Visual evidence: the CMM core against the GRU control on held-out clips, tick by tick.

Both runs share every input, the question heads and the training recipe; only the temporal core differs.
Each decides from its own belief (mirrored-view samples, expected-score decision). The script

  1. scores both on everything they never saw (all of val_seen + TartanDrive fold 0) and prints the
     time-sensitive numbers: end-point error, distance travelled, ATE and RPE (pose by pose), stop tick;
  2. writes one GIF per selected clip to worldnav/docs/: the recorded frames next to a bird's-eye view
     in which the recorded path and both predictions advance one pose per tick, and a tick clock that
     marks where each of them stops.

    python -m worldnav.scenarios --cmm c_mir --gru c_gru

The models see only frame 0 and the instruction; the later frames are drawn for the viewer.
Selection is by rule (below), not by hand: per source, the held-out clip of at least 12 poses with the
largest CMM score gain (two for TartanDrive); plus the clip where the GRU beats the CMM by the most,
as the counter-example.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from worldnav import data, decide, metric
from worldnav.predict import DEVICE, RUNS, samples

OUT = Path(__file__).parent / 'docs'
INK, MUTED, GRID, SURFACE = '#191919', '#666666', '#e6e6e6', '#ffffff'
COLOR = {'recorded': INK, 'CMM': '#257de0', 'GRU': '#f47230'}
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf'
S = 2                                    # supersampling factor; frames are drawn large and shrunk
W, H = 780, 430


def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT.format('-Bold' if bold else ''), size * S)
    except OSError:                      # ponytail: default bitmap font if DejaVu is missing
        return ImageFont.load_default()


@torch.no_grad()
def decided(run, split_name, rows):
    """The run's own decision for episodes `rows` -> poses [E, 65, 3], counts [E]."""
    poses, count = samples(run, split_name, 64, tta=True)
    out, n = [], []
    for start in range(0, len(rows), 512):
        r = rows[start:start + 512]
        p, c = decide.pick(poses[r].to(DEVICE), count[r].to(DEVICE), 'smooth', refs=64)
        out.append(p.cpu()); n.append(c.cpu())
    return torch.cat(out).double().numpy(), torch.cat(n).numpy()


def held_out():
    """(split, episode rows) of everything dev runs never saw."""
    seen, unseen = data.load('val_seen'), data.load('val_unseen')
    return [(seen, np.arange(len(seen))), (unseen, np.flatnonzero(data.folds(unseen, 5)[unseen.traj_index] == 0))]


def compare(cmm, gru):
    """Per-episode records of both runs on the held-out clips."""
    records = []
    for split, rows in held_out():
        ti = split.traj_index[rows]
        truth, tn = split.poses[ti], split.length[ti]
        chosen = {name: decided(run, split.name, rows) for name, run in (('CMM', cmm), ('GRU', gru))}
        score = {name: metric.score_pairs(p, n, truth, tn) for name, (p, n) in chosen.items()}
        for i, e in enumerate(rows):
            records.append({'split': split.name, 'episode': int(e), 'id': split.episode_id[e], 'source': data.SOURCES[split.source[ti[i]]],
                            'true_count': int(tn[i]), 'truth': truth[i, :tn[i]],
                            **{f'{k}_count': int(chosen[k][1][i]) for k in chosen},
                            **{f'{k}_path': chosen[k][0][i, :chosen[k][1][i]] for k in chosen},
                            **{f'{k}_{c}': float(score[k][i, j]) for k in chosen for j, c in enumerate(metric.COLUMNS)}})
    return records


def report(records):
    """Time-sensitive numbers of both cores, in-domain and on TartanDrive."""
    table = {}
    for label, keep in (('in-domain', lambda r: r['source'] != 'tartan'), ('TartanDrive', lambda r: r['source'] == 'tartan')):
        part = [r for r in records if keep(r)]
        table[label] = {'episodes': len(part)}
        for k in ('CMM', 'GRU'):
            off = np.array([abs(r[f'{k}_count'] - r['true_count']) for r in part])
            long = lambda q: np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1).sum()
            far = np.array([abs(long(r[f'{k}_path']) - long(r['truth'])) / max(long(r['truth']), 0.1) for r in part])
            end = np.array([np.linalg.norm(r[f'{k}_path'][-1, :2] - r['truth'][-1, :2]) for r in part])
            table[label][k] = {'score': 100 * np.mean([r[f'{k}_score'] for r in part]), 'success_rate': np.mean([r[f'{k}_sr'] for r in part]),
                               'end_point_error_m': end.mean(), 'distance_error': np.median(far), 'ate': np.mean([r[f'{k}_ate'] for r in part]),
                               'rpe': np.mean([r[f'{k}_rpe'] for r in part]), 'stop_tick_error': off.mean(), 'stop_within_2_ticks': np.mean(off <= 2)}
        gain = np.array([r['CMM_score'] - r['GRU_score'] for r in part])
        table[label]['cmm_better'], table[label]['gru_better'] = float(np.mean(gain > 0.02)), float(np.mean(gain < -0.02))
        print(f'{label} ({len(part)} episodes): CMM better on {table[label]["cmm_better"]:.2f}, GRU better on {table[label]["gru_better"]:.2f}')
        for k in ('CMM', 'GRU'):
            print(f'  {k}  ' + '  '.join(f'{name} {value:.3f}' for name, value in table[label][k].items()))
    return table


def select(records, per_source=1, tartan=2):
    """Per source, the clips of at least 12 poses with the largest CMM score gain; and the GRU's best win."""
    picked = []
    for source in data.SOURCES:
        timed = [r for r in records if r['source'] == source and r['true_count'] >= 12]
        timed.sort(key=lambda r: r['GRU_score'] - r['CMM_score'])
        seen_traj = set()
        for r in timed:                      # one instruction style per trajectory
            if r['id'].rsplit('_', 1)[0] not in seen_traj and len(seen_traj) < (tartan if source == 'tartan' else per_source):
                seen_traj.add(r['id'].rsplit('_', 1)[0]); picked.append((f'{source}_{len(seen_traj)}', r))
    picked.append(('counter_example', min(records, key=lambda r: r['CMM_score'] - r['GRU_score'])))
    return picked


def frames_of(record):
    folder = Path(data.load(record['split']).image[data.load(record['split']).traj_index[record['episode']]]).parent
    paths = sorted(folder.glob('*.jpg'), key=lambda p: int(p.stem))
    return [Image.open(p).convert('RGB') for p in paths]


def birdseye(d, box, paths, hues, t, faint=(), extent=None, small=False):
    """Bird's-eye view in `box` (forward is up, left is left), drawn at S x: every path of `paths` {label: poses}
    up to tick t, a circle while it moves and a square once it has stopped. `faint` paths are drawn whole, in grey.
    `extent` (paths) fixes the scale, so that several boxes share it; `small` draws a compact panel without caption."""
    line = lambda xy, **kw: d.line([(x * S, y * S) for x, y in xy], **{**kw, 'width': kw.get('width', 1) * S})
    pts = np.concatenate([p[:, :2] for p in (list(paths.values()) + list(faint) if extent is None else extent)])
    lo, hi = pts.min(0), pts.max(0)
    span = max(hi[0] - lo[0], (hi[1] - lo[1]) * (box[3] - box[1]) / (box[2] - box[0]), 0.5) * 1.15
    scale = (box[3] - box[1]) / span
    centre = (lo + hi) / 2
    to_px = lambda xy: ((box[0] + box[2]) / 2 - (xy[1] - centre[1]) * scale, (box[1] + box[3]) / 2 - (xy[0] - centre[0]) * scale)
    metre = 10.0 ** np.floor(np.log10(span / 2.5)); metre = metre * (5 if span / 2.5 >= 5 * metre else 2 if span / 2.5 >= 2 * metre else 1)
    d.rectangle([box[0] * S, box[1] * S, box[2] * S, box[3] * S], outline=GRID, width=S)
    if not small:
        d.text((box[0] * S, (box[1] - 20) * S), "bird's-eye view, forward is up", font=font(11), fill=MUTED)
    bar = (box[0] + 12, box[3] - 14)
    if box[2] - box[0] >= 100:                 # a thumbnail has no room for the scale bar
        line([bar, (bar[0] + metre * scale, bar[1])], fill=MUTED, width=2)
        d.text((bar[0] * S, (bar[1] - 16) * S), f'{metre:g} m', font=font(10), fill=MUTED)
    for p in faint:
        line([to_px(q) for q in p[:, :2]], fill='#c4c4c4', width=1, joint='curve')
    labels = list(paths)
    for label in labels[:1] + labels[:0:-1]:                     # the first (recorded) path is widest and drawn first
        p = paths[label][:t + 1]
        xy = [to_px(q) for q in p[:, :2]]
        if len(xy) > 1:
            line(xy, fill=hues[label], width=(5 if label == labels[0] else 3) - small, joint='curve')
        x, y = xy[-1]
        r = (6 if label == labels[0] else 5) - 2 * small
        if t >= len(paths[label]) - 1:                           # stopped: a square with a surface ring
            d.rectangle([(x - r - 1) * S, (y - r - 1) * S, (x + r + 1) * S, (y + r + 1) * S], fill=SURFACE)
            d.rectangle([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], fill=hues[label])
        else:
            d.ellipse([(x - r - 1) * S, (y - r - 1) * S, (x + r + 1) * S, (y + r + 1) * S], fill=SURFACE)
            d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], fill=hues[label])


def render(name, record, instruction):
    """One GIF: recorded frames | bird's-eye view, one pose per tick | tick clock with the three stops."""
    paths = {'recorded': record['truth'], 'CMM': record['CMM_path'], 'GRU': record['GRU_path']}
    pictures = frames_of(record)
    ticks = max(len(p) for p in paths.values())
    box = (360, 96, 764, 330)
    text = textwrap.wrap(instruction, 96)[:3]
    out = []
    for t in list(range(ticks)) + [ticks - 1] * 12:
        im = Image.new('RGB', (W * S, H * S), SURFACE)
        d = ImageDraw.Draw(im)
        line = lambda xy, **kw: d.line([(x * S, y * S) for x, y in xy], **{**kw, 'width': kw.get('width', 1) * S})
        write = lambda xy, s, f, fill=INK: d.text((xy[0] * S, xy[1] * S), s, font=f, fill=fill)
        for i, row in enumerate(text):
            write((16, 12 + 17 * i), row + (' …' if i == 2 and len(textwrap.wrap(instruction, 96)) > 3 else ''), font(12), INK)
        # recorded frame
        pic = pictures[min(t, len(pictures) - 1)]
        w = 328; h = min(int(w * pic.height / pic.width), 234)
        im.paste(pic.resize((w * S, h * S), Image.BICUBIC), (16 * S, (96 + (234 - h) // 2) * S))
        write((16, 76), 'input: frame 0 + instruction' if t == 0 else f'recorded frame {min(t, len(pictures) - 1)} (not seen by the model)', font(11), MUTED)
        birdseye(d, box, paths, COLOR, t)
        # tick clock: one track per path, filled up to the current tick, a square at its stop
        x0, x1 = 150, 764
        at = lambda k: x0 + (x1 - x0) * k / max(ticks - 1, 1)
        write((16, 344), f'tick {t:2d}', font(12, True))
        for i, label in enumerate(('recorded', 'CMM', 'GRU')):
            y = 350 + 24 * i + 8
            stop = len(paths[label]) - 1
            caption = label if label == 'recorded' else f"{label}  score {100 * record[label + '_score']:.0f}"
            d.rectangle([84 * S, (y - 5) * S, 94 * S, (y + 5) * S], fill=COLOR[label])
            write((98, y - 8), caption if label == 'recorded' else label, font(11))
            line([(x0, y), (x1, y)], fill=GRID, width=2)
            line([(x0, y), (at(min(t, stop)), y)], fill=COLOR[label], width=3)
            d.rectangle([(at(stop) - 5) * S, (y - 5) * S, (at(stop) + 5) * S, (y + 5) * S], fill=COLOR[label] if t >= stop else SURFACE, outline=COLOR[label], width=2 * S)
            note = f'stops at tick {stop}' + ('' if label == 'recorded' else f" · score {100 * record[label + '_score']:.0f}")
            write((min(at(stop) + 10, x1 - 150), y - 20 if at(stop) > x1 - 160 else y - 8), note, font(10), MUTED) if t >= stop else None
        out.append(im.resize((W, H), Image.LANCZOS).quantize(colors=128, method=Image.MEDIANCUT, dither=Image.NONE))
    OUT.mkdir(exist_ok=True)
    out[0].save(OUT / f'{name}.gif', save_all=True, append_images=out[1:], duration=220, loop=0, optimize=True)
    return OUT / f'{name}.gif'


def bars(name, title, labels, series, note='', top=100.0, hues=None, fmt='{:.1f}'):
    """Grouped horizontal bars from zero -> docs/<name>.png. series: {legend: values per label}, in the fixed order blue, orange."""
    hues = hues or [COLOR['CMM'], COLOR['GRU']]
    each, gap, left, right, head = (20 if len(series) < 3 else 14), 16, 300, 70, 70 if len(series) > 1 else 46
    w, h = 780, head + len(labels) * (len(series) * each + gap) + (30 if note else 8)
    im = Image.new('RGB', (w * S, h * S), SURFACE)
    d = ImageDraw.Draw(im)
    d.text((16 * S, 12 * S), title, font=font(13, True), fill=INK)
    if len(series) > 1:                                         # legend; a single series is named by the title
        x = 16
        for hue, legend in zip(hues, series):
            d.rectangle([x * S, 40 * S, (x + 10) * S, 50 * S], fill=hue)
            d.text(((x + 16) * S, 38 * S), legend, font=font(11), fill=INK)
            x += 34 + int(d.textlength(legend, font=font(11)) / S)
    for i, label in enumerate(labels):
        y = head + i * (len(series) * each + gap)
        rows = textwrap.wrap(label, 40)[:2]
        for j, row in enumerate(rows):
            d.text((16 * S, (y + len(series) * each / 2 - 8 * len(rows) + 16 * j) * S), row, font=font(11), fill=INK)
        for k, (hue, values) in enumerate(zip(hues, series.values())):
            if values[i] is None:
                continue
            x1 = left + (w - left - right) * values[i] / top
            d.rounded_rectangle([left * S, (y + k * each + 1) * S, x1 * S, (y + (k + 1) * each - 1) * S], radius=4 * S, fill=hue, corners=(False, True, True, False))
            d.text(((x1 + 6) * S, (y + k * each + (each - 14) // 2) * S), fmt.format(values[i]), font=font(11), fill=INK)
    d.line([(left * S, (head - 4) * S), (left * S, (h - (30 if note else 8)) * S)], fill=MUTED, width=S)
    if note:
        d.text((16 * S, (h - 22) * S), note, font=font(10), fill=MUTED)
    OUT.mkdir(exist_ok=True)
    im.resize((w, h), Image.LANCZOS).save(OUT / f'{name}.png')


def belief(name, run, record, instruction):
    """One GIF of the decision: the run's 64 sampled trajectories grow tick by tick, then the chosen one is drawn over them."""
    poses, count = samples(run, record['split'], 64, tta=True)
    poses, count = poses[record['episode']].numpy(), count[record['episode']].numpy()
    picture = frames_of(record)[0]
    box = (360, 96, 764, 400)
    pts = np.concatenate([p[:n, :2] for p, n in zip(poses, count)] + [record['truth'][:, :2]])
    lo, hi = pts.min(0), pts.max(0)
    span = max(hi[0] - lo[0], (hi[1] - lo[1]) * (box[3] - box[1]) / (box[2] - box[0]), 0.5) * 1.1
    scale, centre = (box[3] - box[1]) / span, (lo + hi) / 2
    to_px = lambda xy: ((box[0] + box[2]) / 2 - (xy[1] - centre[1]) * scale, (box[1] + box[3]) / 2 - (xy[0] - centre[0]) * scale)
    ticks, text, out = int(count.max()), textwrap.wrap(instruction, 96)[:3], []
    for t in list(range(ticks)) + [ticks] * 14:
        im = Image.new('RGB', (W * S, 416 * S), SURFACE)
        d = ImageDraw.Draw(im)
        line = lambda xy, fill, width: d.line([(x * S, y * S) for x, y in xy], fill=fill, width=width * S, joint='curve')
        for i, row in enumerate(text):
            d.text((16 * S, (12 + 17 * i) * S), row, font=font(12), fill=INK)
        w = 328; h = min(int(w * picture.height / picture.width), 234)
        im.paste(picture.resize((w * S, h * S), Image.BICUBIC), (16 * S, 96 * S))
        d.text((16 * S, 76 * S), 'the only input: frame 0 + the instruction', font=font(11), fill=MUTED)
        done = t >= ticks
        d.text((box[0] * S, 76 * S), 'decision: the sample with the best expected score' if done else f'belief: 64 sampled trajectories, tick {t}', font=font(11), fill=MUTED)
        d.rectangle([box[0] * S, box[1] * S, box[2] * S, box[3] * S], outline=GRID, width=S)
        for p, n in zip(poses, count):
            xy = [to_px(q) for q in p[:min(n, t + 1), :2]]
            if len(xy) > 1:
                line(xy, '#9fc6f3', 1)
            if t + 1 >= n:                                       # this sample has stopped
                x, y = xy[-1]; d.ellipse([(x - 2) * S, (y - 2) * S, (x + 2) * S, (y + 2) * S], fill='#5a9be6')
        if done:
            for label, width in (('recorded', 5), ('CMM', 4)):
                xy = [to_px(q) for q in (record['truth'] if label == 'recorded' else record['CMM_path'])[:, :2]]
                line(xy, COLOR[label], width)
                x, y = xy[-1]
                d.rectangle([(x - 7) * S, (y - 7) * S, (x + 7) * S, (y + 7) * S], fill=SURFACE)
                d.rectangle([(x - 6) * S, (y - 6) * S, (x + 6) * S, (y + 6) * S], fill=COLOR[label])
            for i, (label, caption) in enumerate((('CMM', f"chosen path, score {100 * record['CMM_score']:.0f}"), ('recorded', 'recorded path (never seen)'))):
                d.rectangle([24 * S, (346 + 22 * i) * S, 34 * S, (356 + 22 * i) * S], fill=COLOR[label])
                d.text((40 * S, (344 + 22 * i) * S), caption, font=font(11), fill=INK)
        out.append(im.resize((W, 416), Image.LANCZOS).quantize(colors=128, method=Image.MEDIANCUT, dither=Image.NONE))
    out[0].save(OUT / f'{name}.gif', save_all=True, append_images=out[1:], duration=220, loop=0, optimize=True)


def clock(run):
    """The synchroniser's learned memory horizons -> docs/clock.png. A pair with decay r weights the activity
    of k ticks ago by exp(-r k), so its horizon is 1 / (1 - exp(-r)) ticks."""
    state = torch.load(RUNS / run / 'model.pt', map_location='cpu', weights_only=False)['model']
    r = 15 * torch.sigmoid(state['core.cell.synchronizer.parametrizations.r.original'].float())      # Bounded(0, 15)
    horizon = (1 / (1 - torch.exp(-r))).numpy()
    edges = [1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 31, np.inf]
    names = ['1', '1.5', '2', '3', '4', '6', '8', '12', '16', '24', '31+']
    share = np.histogram(horizon, edges)[0] / len(horizon)
    w, h = 720, 300
    im = Image.new('RGB', (w * S, h * S), SURFACE)
    d = ImageDraw.Draw(im)
    left, bottom, top, width = 56, 236, 44, (w - 80) / len(names)
    d.text((16 * S, 12 * S), f'Memory horizon of the {len(horizon)} synchrony channels ({run}), share of channels', font=font(12, True), fill=INK)
    peak = max(share.max(), 0.01)
    for frac in (0.5, 1.0):
        y = bottom - (bottom - top) * frac
        d.line([(left * S, y * S), ((w - 24) * S, y * S)], fill=GRID, width=S)
        d.text((16 * S, (y - 7) * S), f'{100 * peak * frac:.0f}%', font=font(10), fill=MUTED)
    for i, (name, s) in enumerate(zip(names, share)):
        x0, x1, y = left + i * width + 2, left + (i + 1) * width - 2, bottom - (bottom - top) * s / peak
        d.rounded_rectangle([x0 * S, y * S, x1 * S, bottom * S], radius=4 * S, fill=COLOR['CMM'], corners=(True, True, False, False))
        d.text(((x0 + x1) / 2 * S, (y - 9) * S), f'{100 * s:.0f}%', font=font(10), fill=INK, anchor='mm')
        d.text((x0 * S, (bottom + 6) * S), name, font=font(10), fill=MUTED)
    d.line([(left * S, bottom * S), ((w - 24) * S, bottom * S)], fill=MUTED, width=S)
    d.text((left * S, (bottom + 26) * S), 'horizon in ticks (lower edge of each bin; one tick = one pose; recorded clips have 8 to 31 poses)', font=font(10), fill=MUTED)
    OUT.mkdir(exist_ok=True)
    im.resize((w, h), Image.LANCZOS).save(OUT / 'clock.png')
    summary = {'run': run, 'channels': len(horizon), 'under_2_ticks': float((horizon < 2).mean()), 'from_2_to_8_ticks': float(((horizon >= 2) & (horizon < 8)).mean()),
               'over_8_ticks': float((horizon >= 8).mean()), 'median_ticks': float(np.median(horizon)), 'longest_ticks': float(horizon.max())}
    print('clock', summary)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cmm', default='c_mir')
    p.add_argument('--gru', default='c_gru')
    p.add_argument('--clock', default='mir_all', help='run whose learned memory horizons are drawn')
    args = p.parse_args()
    timing = clock(args.clock)
    records = compare(args.cmm, args.gru)
    table = report(records)
    chosen = []
    for name, r in select(records):
        split = data.load(r['split'])
        path = render(name, r, split.instruction[r['episode']])
        chosen.append({'gif': path.name, 'id': r['id'], 'source': r['source'], 'instruction': split.instruction[r['episode']],
                       'true_count': r['true_count'], 'CMM_count': r['CMM_count'], 'GRU_count': r['GRU_count'],
                       'CMM_score': 100 * r['CMM_score'], 'GRU_score': 100 * r['GRU_score']})
        print(f"{path.name}: {r['id']} recorded {r['true_count']} poses, CMM {r['CMM_count']} (score {100 * r['CMM_score']:.0f}), GRU {r['GRU_count']} (score {100 * r['GRU_score']:.0f})")
    first = next(r for n, r in select(records) if n == 'recon_1')
    belief('belief', args.cmm, first, data.load(first['split']).instruction[first['episode']])
    (OUT / 'scenarios.json').write_text(json.dumps({'cmm': args.cmm, 'gru': args.gru, 'clock': timing, 'held_out': table, 'clips': chosen}, indent=1))


if __name__ == '__main__':
    main()
