"""Post-deadline: every core and neck variant on the same held-out clip, tick by tick -> docs/cores_*.gif, cores_clips.json.

    python -m worldnav.cores        # needs the analysis models of worldnav.robust.LABEL in runs/

Clips: of the 240 held-out clips drawn by worldnav.imagine.draw (48 per source, seeded), per domain (in-domain,
TartanDrive) the clip of at least 12 poses on which the models' clean scores differ most (largest standard
deviation). No model is favoured by that rule. Each clip is drawn twice: with the decisions made from the clean
frame 0, and with the decisions made from frame 0 under Gaussian noise (sigma 25), the weak point of README 7.2.
Every panel shows the recorded path (black) and one model's decision (64 samples, the usual decision rule).
"""

from __future__ import annotations

import json
import textwrap

import numpy as np
from PIL import Image, ImageDraw

from worldnav import data, features, imagine, robust, scenarios
from worldnav.predict import RUNS, load_run

NOISE = 'Gaussian noise (sigma 25)'
SHORT = {'c_mir': 'CMM core', 'c_gru': 'GRU control', 'c_aug': 'CMM + corrupted training', 'c_kc': 'CMM + Kenyon code', 'c_kcd': 'Kenyon + dendrites',
         'c_ctm': 'CTM', 'c_pctm': 'Plastic CTM', 'c_prnn': 'Plastic RNN', 'c_stpn': 'STPN'}
HUE = {'c_mir': scenarios.COLOR['CMM'], 'c_gru': scenarios.COLOR['GRU'], 'c_aug': '#1a9f77', 'c_kc': '#c2428a', 'c_kcd': '#b8860b'}
PLASTIC = '#8a57d6'                      # the four plastic-rnns cores share one colour; the panel title names the model


def held_out_records():
    records = []
    for split, rows in scenarios.held_out():
        ti = split.traj_index[rows]
        records += [{'split': split.name, 'episode': int(e), 'id': split.episode_id[e], 'source': data.SOURCES[split.source[t]],
                     'true_count': int(split.length[t]), 'truth': split.poses[t, :split.length[t]]} for e, t in zip(rows, ti)]
    return records


def held_out_clips(per_source=48):
    return imagine.draw(held_out_records(), per_source)


def film(name, r, paths, scores, picture, note):
    """GIF: recorded frames and the input picture on the left; one bird's-eye panel per model, all at one scale."""
    S, font, INK, MUTED = scenarios.S, scenarios.font, scenarios.INK, scenarios.MUTED
    frames = scenarios.frames_of(r)
    text = textwrap.wrap(data.load(r['split']).instruction[r['episode']], 104)
    text = text[:2] if len(text) <= 2 else [text[0], text[1] + ' …']
    runs, ticks = list(paths), max(len(p) for p in list(paths.values()) + [r['truth']])
    extent = list(paths.values()) + [r['truth']]
    out = []
    for t in list(range(ticks)) + [ticks - 1] * 12:
        im = Image.new('RGB', (780 * S, 530 * S), scenarios.SURFACE)
        d = ImageDraw.Draw(im)
        write = lambda xy, s, f, fill=INK: d.text((xy[0] * S, xy[1] * S), s, font=f, fill=fill)
        for j, row in enumerate(text):
            write((12, 8 + 17 * j), row, font(12))
        for j, (caption, pic) in enumerate(((f'recorded frame {min(t, len(frames) - 1)} (never seen)', frames[min(t, len(frames) - 1)]), (note, picture))):
            h = min(int(220 * pic.height / pic.width), 165)
            write((12, 56 + 222 * j), caption, font(10), MUTED)
            im.paste(pic.resize((220 * S, h * S), Image.BICUBIC), (12 * S, (74 + 222 * j) * S))
        write((12, 500), f'tick {t}', font(11, True))
        for k, run in enumerate(runs):
            x, y = 248 + 178 * (k % 3), 56 + 158 * (k // 3)
            hue = HUE.get(run, PLASTIC)
            d.rectangle([x * S, (y + 16) * S, (x + 170) * S, (y + 19) * S], fill=hue)
            write((x, y), SHORT[run], font(10))
            scenarios.birdseye(d, (x, y + 22, x + 170, y + 146), {'recorded': r['truth'], run: paths[run]}, {'recorded': INK, run: hue}, t, extent=extent, small=True)
            write((x + 170 - 54, y + 26), f'score {100 * scores[run]:.0f}', font(10), MUTED)
        out.append(im.resize((780, 530), Image.LANCZOS).quantize(colors=255, method=Image.FASTOCTREE, dither=Image.NONE))   # median cut merges the thin coloured paths
    out[0].save(scenarios.OUT / f'{name}.gif', save_all=True, append_images=out[1:], duration=220, loop=0, optimize=True)


def main():
    runs = [run for run in robust.LABEL if (RUNS / run / 'model.pt').exists()]
    clips = held_out_clips()
    models = {run: load_run(run) for run in runs}
    clean = {'pixels': {s: features.pixels(s) for s in robust.SPLITS}, 'texts': {s: features.texts(s) for s in robust.SPLITS}}
    paths = {'clean': imagine.decisions(models, clips, 1)}
    with robust.corrupted('picture', robust.PICTURE[NOISE], clean):
        paths['noise'] = imagine.decisions(models, clips, 1)
    score = {c: {run: np.array([imagine.scores_of(r, p)[0] for r, p in zip(clips, paths[c][run])]) for run in runs} for c in paths}
    tartan = np.array([r['source'] == 'tartan' for r in clips])
    long = np.array([r['true_count'] >= 12 for r in clips])
    spread = np.stack([score['clean'][run] for run in runs]).std(0)
    result = {'clips': len(clips), 'rule': 'per domain, the clip of at least 12 poses with the largest standard deviation of clean scores across the models',
              'mean score over the clips': {c: {run: {'in-domain': 100 * float(score[c][run][~tartan].mean()), 'TartanDrive': 100 * float(score[c][run][tartan].mean())} for run in runs} for c in paths},
              'films': {}}
    for domain, rows in (('indomain', ~tartan & long), ('tartan', tartan & long)):
        c = int(np.flatnonzero(rows)[spread[rows].argmax()])
        r, split = clips[c], imagine.split_of(clips[c]['split'])
        px = clean['pixels'][r['split']][split.traj_index[r['episode']]][None]
        as_picture = lambda x: Image.fromarray(x[0].permute(1, 2, 0).numpy())
        for condition, picture, note in (('clean', as_picture(px), 'input: frame 0'), ('noise', as_picture(robust.PICTURE[NOISE](px)), 'input: frame 0 with Gaussian noise (σ 25)')):
            film(f'cores_{domain}_{condition}', r, {run: paths[condition][run][c][0] for run in runs}, {run: score[condition][run][c] for run in runs}, picture, note)
        result['films'][domain] = {'id': r['id'], 'source': r['source'], 'recorded poses': r['true_count'],
                                   **{condition: {run: {'score': 100 * float(score[condition][run][c]), 'poses': len(paths[condition][run][c][0])} for run in runs} for condition in paths}}
        print(domain, r['id'], {condition: {run: round(100 * float(score[condition][run][c])) for run in runs} for condition in paths}, flush=True)
    for c in paths:
        print(c, {run: (round(v['in-domain'], 1), round(v['TartanDrive'], 1)) for run, v in result['mean score over the clips'][c].items()}, flush=True)
    (scenarios.OUT / 'cores_clips.json').write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
