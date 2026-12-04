"""Post-deadline analysis with a pretrained action world model: imagine where a path leads, compare with the recording.

World model: OpenNWM (arXiv:2611.01844, CDiT-B/2, the released real-action stage-2 checkpoint), used as released:
the first frame repeated as its four context frames (its single-image mode), one jump per horizon conditioned on
the pose reached after t ticks (x forward and y left in units of the source's waypoint spacing, yaw in radians)
and on the relative time t/128, 250 DDPM steps.

    python -m worldnav.imagine --cmm c_mir --gru c_gru      # -> worldnav/docs/imagine*.json, imagine*.png, imagine_*.gif

For held-out clips of at least 17 poses (a seeded draw of --clips per source, one per trajectory) and the horizons
1 s, 2 s and 4 s, the world model imagines the view after following (a) the recorded path, (b) the CMM head's
path, (c) the GRU control's path, (d) no motion. Each picture is compared with the recorded frame by LPIPS
(AlexNet; lower = closer). (a) against (d) says whether the world model is a usable judge on that kind of scene;
(b) against (c) is the comparison of the two cores.

The world model as the decider (--select 8): for the same clips it gets the CMM head's decision and 7 other samples
of its belief, imagines the three horizons along each, and submits the candidate whose imagined views (i) match the
instruction best (SigLIP 2; allowed inputs only) or (ii) are closest to the recorded frames (LPIPS; reads held-out
frames, so an upper reference). The official score of each submitted path goes to docs/imagine_select.json and .png;
the clips with its largest gain and loss over the head's decision are filmed (imagine_choice*.gif).

Robustness (--robust): the same test with frame 0 clean, with Gaussian noise and JPEG-compressed, for the head and the
world model alike: is the world model still a judge, does its choice by a (clean) goal picture beat the head's decision,
and how does that compare with the head trained with corrupted pictures (--aug) -> docs/imagine_robust.json, .png, .gif.

Analysis only. The world model was trained on the raw source datasets (RECON, HuRoN, SCAND, TartanDrive;
GoStanford is held out by its authors), so under rule 4 it must not feed a submitted model, and it does not.

Setup (nothing in the submission needs it, so it is not in requirements.txt):
    git clone https://github.com/OpenSpace-Lab/OpenNWM external/opennwm
    hf download LittleB0sS/OpenNWM opennwm-nav15-stage2-joint100k.pth.tar configs/opennwm-nav15-stage2.yaml --local-dir ~/.cache/worldnav/opennwm
    uv pip install --no-deps --target external/pydeps diffusers lpips
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from worldnav import data, decide, features, metric, robust, scenarios
from worldnav.predict import DEVICE, load_run, samples

NWM = data.ROOT / 'external/opennwm/nwm'
WEIGHTS = Path.home() / '.cache/worldnav/opennwm'
SPACING = {'recon': 0.25, 'huron': 0.255, 'scand': 0.38, 'tartan': 0.72, 'gostanford': 0.12}   # metres per 4 Hz frame, from the checkpoint's config
HORIZONS = (4, 8, 16)                    # ticks; our clips step at about 4 Hz (median step per source matches SPACING, TartanDrive excepted)
PATHS = {'recorded': 'truth', 'CMM': 'CMM_path', 'GRU': 'GRU_path', 'no motion': None}
HUES = [scenarios.INK, scenarios.COLOR['CMM'], scenarios.COLOR['GRU'], '#a8a8a8']
BATCH = 256
split_of = functools.lru_cache(maxsize=None)(data.load)       # data.load reads the split from disk on every call
CHOICE = '#b8860b'                       # the world model's choice; blue stays the head's decision


def world_model():
    sys.path[:0] = [str(NWM), str(data.ROOT / 'external/pydeps')]
    from diffusers import AutoencoderKL
    from diffusion import create_gaussian_diffusion
    spec = importlib.util.spec_from_file_location('opennwm_models', NWM / 'models.py')   # `models` is already the CMM library's name
    nwm = importlib.util.module_from_spec(spec); spec.loader.exec_module(nwm)
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(WEIGHTS / 'configs/opennwm-nav15-stage2.yaml')
    model = nwm.CDiT_B_2(input_size=28, in_channels=4, context_size=4, motion_condition=cfg.motion_condition,
                         training_stage='real_finetune', action_mode='real', finetune=cfg.finetune)
    state = torch.load(WEIGHTS / 'opennwm-nav15-stage2-joint100k.pth.tar', map_location='cpu', weights_only=False)['ema']
    model.load_state_dict(state, strict=True)
    vae = AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-ema')
    return model.to(DEVICE).eval(), create_gaussian_diffusion(timestep_respacing='', for_eval=True, eval_timestep_respacing=250), vae.to(DEVICE).eval()


def prepare(picture: Image.Image) -> torch.Tensor:
    """The world model's own preprocessing: 4:3 centre crop, squash to 224 x 224, scale to [-1, 1]."""
    w, h = picture.size
    cw, ch = (int(h * 4 / 3), h) if w > h else (w, int(w * 3 / 4))
    picture = picture.crop(((w - cw) // 2, (h - ch) // 2, (w - cw) // 2 + cw, (h - ch) // 2 + ch)).resize((224, 224), Image.BILINEAR)
    return torch.from_numpy(np.asarray(picture).copy()).permute(2, 0, 1).float() / 127.5 - 1


def action_of(path, tick: int, source: str) -> list:
    """Pose reached after `tick` ticks (a path that has stopped stays where it is) in the world model's units."""
    x, y, yaw = (0.0, 0.0, 0.0) if path is None else path[min(tick, len(path) - 1)]
    return [x / SPACING[source], y / SPACING[source], float(np.arctan2(np.sin(yaw), np.cos(yaw)))]


@torch.no_grad()
def imagine(wm, first, action, ticks, noise):
    """first [n, 3, 224, 224] in [-1, 1], action [n, 3], ticks [n], noise [n, 4, 28, 28] -> pictures [n, 3, 224, 224] in [-1, 1]."""
    model, diffusion, vae = wm
    out = []
    for i in range(0, len(first), BATCH):
        z = vae.encode(first[i:i + BATCH].to(DEVICE)).latent_dist.sample() * 0.18215
        kwargs = {'x_cond': z[:, None].expand(-1, 4, -1, -1, -1).contiguous(), 'rel_t': ticks[i:i + BATCH].float().to(DEVICE) / 128,
                  'motion': {'real': {'indices': torch.arange(len(z), device=DEVICE), 'values': action[i:i + BATCH].float().to(DEVICE)}}}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = diffusion.p_sample_loop(model.forward, z.shape, noise=noise[i:i + BATCH].to(DEVICE), model_kwargs=kwargs, device=DEVICE, clip_denoised=False)
        out.append(vae.decode(z.float() / 0.18215).sample.clamp(-1, 1).cpu())
        print(f'  imagined {min(i + BATCH, len(first))}/{len(first)}', flush=True)
    return torch.cat(out)


def draw(records, per_source, seed=0):
    """A seeded draw of held-out clips long enough for the 4 s horizon, one instruction style per trajectory."""
    rng, picked = np.random.default_rng(seed), []
    for source in data.SOURCES:
        by_traj = {}
        for r in records:
            if r['source'] == source and r['true_count'] > max(HORIZONS):
                by_traj.setdefault(r['id'].rsplit('_', 1)[0], r)
        keys = sorted(by_traj)
        picked += [by_traj[keys[i]] for i in rng.permutation(len(keys))[:per_source]]
    return picked


def lpips_distance():
    sys.path.insert(0, str(data.ROOT / 'external/pydeps'))
    import lpips
    return lpips.LPIPS(net='alex', verbose=False).to(DEVICE)


def measure(wm, clips):
    distance = lpips_distance()
    first, real, action, ticks, noise, key = [], [], [], [], [], []
    g = torch.Generator().manual_seed(0)
    for c, r in enumerate(clips):
        frames = scenarios.frames_of(r)
        start = prepare(frames[0])
        for t in HORIZONS:
            same = torch.randn(4, 28, 28, generator=g)                  # the four paths of one clip start from the same noise
            for name, field in PATHS.items():
                first.append(start); real.append(prepare(frames[t])); noise.append(same); ticks.append(t)
                action.append(action_of(None if field is None else r[field], t, r['source'])); key.append((c, t, name))
    torch.manual_seed(0)
    pictures = imagine(wm, torch.stack(first), torch.tensor(action), torch.tensor(ticks), torch.stack(noise))
    real = torch.stack(real)
    with torch.no_grad():
        d = torch.cat([distance(pictures[i:i + 512].to(DEVICE), real[i:i + 512].to(DEVICE)).flatten().cpu() for i in range(0, len(real), 512)]).numpy()
    return {k: float(v) for k, v in zip(key, d)}


def table(clips, d):
    out = {}
    for source in data.SOURCES + ('all',):
        rows = [c for c, r in enumerate(clips) if source in (r['source'], 'all')]
        mean = lambda name, t: float(np.mean([d[c, t, name] for c in rows]))
        both = lambda name: np.array([np.mean([d[c, t, name] for t in HORIZONS]) for c in rows])
        out[source] = {'clips': len(rows), **{name: {**{f'{t // 4} s': mean(name, t) for t in HORIZONS}, 'mean': float(both(name).mean())} for name in PATHS},
                       'cmm_closer': float(np.mean(both('CMM') < both('GRU'))), 'recorded_closer_than_no_motion': float(np.mean(both('recorded') < both('no motion')))}
        print(f"{source:10s} {len(rows):3d} clips  " + '  '.join(f"{name} {out[source][name]['mean']:.3f}" for name in PATHS)
              + f"  CMM closer than GRU on {out[source]['cmm_closer']:.2f}  recorded closer than no motion on {out[source]['recorded_closer_than_no_motion']:.2f}", flush=True)
    return out


def film(wm, distance, name, r, paths, hues, faint=(), notes=None, start=None):
    """GIF, tick by tick: the recorded frame and the view the world model imagines along each of `paths` {label: poses}
    (the recorded path first) | bird's-eye view of those paths | LPIPS of each imagined view against the recorded frame.
    `start` replaces frame 0 as the world model's input (a corrupted frame 0) and is shown first."""
    S, MUTED, INK, font = scenarios.S, scenarios.MUTED, scenarios.INK, scenarios.font
    frames, names, notes = scenarios.frames_of(r), list(paths), notes or {}
    ticks = list(range(1, len(frames)))
    same = torch.randn(4, 28, 28, generator=torch.Generator().manual_seed(0))
    action = [action_of(paths[n], t, r['source']) for n in names for t in ticks]
    torch.manual_seed(0)
    first = prepare(frames[0]) if start is None else start
    pictures = imagine(wm, first.expand(len(action), -1, -1, -1), torch.tensor(action), torch.tensor(ticks * len(names)), same.expand(len(action), -1, -1, -1))
    real = torch.stack([prepare(frames[t]) for t in ticks])
    with torch.no_grad():
        far = distance(pictures.to(DEVICE), real.repeat(len(names), 1, 1, 1).to(DEVICE)).flatten().cpu().numpy().reshape(len(names), len(ticks))
    as_image = lambda x: Image.fromarray(((x.permute(1, 2, 0).numpy() + 1) * 127.5).round().astype(np.uint8)).resize((180 * S, 180 * S), Image.BICUBIC)
    instruction = data.load(r['split']).instruction[r['episode']]
    text = textwrap.wrap(instruction, 104)
    text = text[:2] if len(text) <= 2 else [text[0], text[1] + ' …']
    box, (x0, y0, x1, y1) = (12, 306, 384, 524), (444, 314, 606, 496)
    top = max(0.2, float(np.ceil(far.max() * 5) / 5))
    at = lambda k, v: (x0 + (x1 - x0) * k / max(len(ticks) - 1, 1), y1 - (y1 - y0) * v / top)
    out = []
    for i in ([-1] * 8 if start is not None else []) + list(range(len(ticks))) + [len(ticks) - 1] * 8:
        opening = i < 0                                            # the picture the models were given, before anything moves
        t = 0 if opening else ticks[i]
        im = Image.new('RGB', (780 * S, 540 * S), scenarios.SURFACE)
        d = ImageDraw.Draw(im)
        write = lambda xy, s, f, fill=INK: d.text((xy[0] * S, xy[1] * S), s, font=f, fill=fill)
        for j, row in enumerate(text):
            write((12, 8 + 17 * j), row, font(12))
        for j, title in enumerate(["input: the corrupted frame 0" if opening else 'recorded frame (never seen)'] + [f'imagined: {n}' for n in names]):
            x = 12 + 192 * j
            d.rectangle([x * S, 68 * S, (x + 180) * S, 72 * S], fill=hues[names[j - 1]] if j else MUTED)       # a wide bar: small swatches lose their hue in the GIF palette
            write((x, 50), title, font(11 if d.textlength(title, font=font(11)) <= 180 * S else 10))
            if opening and j:
                d.rectangle([x * S, 74 * S, (x + 180) * S, 254 * S], outline=scenarios.GRID, width=S)
                continue
            im.paste(as_image(first if opening else real[i]) if j == 0 else as_image(pictures[(j - 1) * len(ticks) + i]), (x * S, 74 * S))
            if j and t >= len(paths[names[j - 1]]) - 1:
                write((x, 258), 'has stopped', font(10), MUTED)
        write((12, 258), f'tick {t} of {ticks[-1]}', font(10), MUTED)
        scenarios.birdseye(d, box, paths, hues, 0 if opening else t, faint)
        # distance of each imagined view from the recorded frame, up to this tick
        write((408, 286), 'imagined view vs the recorded frame (LPIPS, lower = closer)', font(11), MUTED)
        for frac in (0.0, 0.5, 1.0):
            y = y1 - (y1 - y0) * frac
            d.line([(x0 * S, y * S), (x1 * S, y * S)], fill=MUTED if frac == 0 else scenarios.GRID, width=S)
            write((408, y - 7), f'{top * frac:.1f}', font(10), MUTED)
        write((x0, y1 + 6), 'tick 1', font(10), MUTED)
        write((x1 - 14, y1 + 6), str(ticks[-1]), font(10), MUTED)
        for k, n in enumerate(names):
            xy = [at(q, far[k, q]) for q in range(i + 1)]
            if len(xy) > 1:
                d.line([(x * S, y * S) for x, y in xy], fill=hues[n], width=2 * S, joint='curve')
            if xy:
                x, y = xy[-1]
                d.ellipse([(x - 5) * S, (y - 5) * S, (x + 5) * S, (y + 5) * S], fill=scenarios.SURFACE)
                d.ellipse([(x - 4) * S, (y - 4) * S, (x + 4) * S, (y + 4) * S], fill=hues[n])
            ly = y0 + 62 * k                                       # legend: a row per path, with its distance at this tick
            d.rectangle([626 * S, (ly + 2) * S, 766 * S, (ly + 6) * S], fill=hues[n])
            write((626, ly + 10), n, font(11))
            write((626, ly + 26), ' · '.join(([] if opening else [f'LPIPS {far[k, i]:.2f}']) + ([notes[n]] if n in notes else [])), font(10), MUTED)
        out.append(im.resize((780, 540), Image.LANCZOS).quantize(colors=255, method=Image.MEDIANCUT, dither=Image.NONE))
    out[0].save(scenarios.OUT / f'{name}.gif', save_all=True, append_images=out[1:], duration=260, loop=0, optimize=True)


def figure(result):
    """docs/imagine.png from the per-source table."""
    labels = {'huron': 'HuRoN', 'recon': 'RECON', 'gostanford': 'GoStanford (unseen by the world model)', 'scand': 'SCAND', 'tartan': 'TartanDrive'}
    scenarios.bars('imagine', 'How far the imagined view is from the recorded one (LPIPS, lower = closer)', list(labels.values()),
                   {f'{name} path' if name != 'no motion' else name: [result[s][name]['mean'] for s in labels] for name in PATHS},
                   'OpenNWM imagines the view 1, 2 and 4 s ahead from frame 0 and a path; mean over the three horizons.', top=0.9, hues=HUES, fmt='{:.3f}')


# ---- the world model as the decider: which of the head's candidate paths would it choose? ----

SELECTORS = ('random', "head's decision", 'WM + instruction', 'WM + goal picture', 'best of the candidates')
VALID = ('huron', 'recon', 'scand')      # sources where the world model is a usable judge (section 7.1 of the README)


def decision_first(decision, smooth, count, k):
    """The decision, then the first k - 1 heading-smoothed samples of the belief that are not the decision again."""
    out = [decision]
    for p, n in zip(smooth, count):
        if len(out) < k and not (n == len(decision) and np.allclose(p[:n, :2], decision[:, :2], atol=1e-4)):
            out.append(p[:n])
    return out


def candidates_of(r, run, k):
    """The head's decision and k - 1 samples of its belief, heading smoothed as the decision's is -> k paths [poses, 3]."""
    poses, count = samples(run, r['split'], 64, tta=True)
    poses, count = poses[r['episode']][None], count[r['episode']][None]
    smooth = decide.heading_variants(poses, count)[0][0, 3 * count.shape[1]:].double().numpy()
    return decision_first(r['CMM_path'], smooth, count[0].numpy(), k)


def scores_of(r, paths):
    """Official score of each path against the clip's recorded path."""
    split = split_of(r['split'])
    ti = split.traj_index[r['episode']]
    pad = lambda p: np.concatenate([p, np.repeat(p[-1:], 65 - len(p), 0)])
    return metric.score_pairs(np.stack([pad(p) for p in paths]), np.array([len(p) for p in paths]),
                              np.repeat(split.poses[ti][None], len(paths), 0), np.repeat(split.length[ti], len(paths)))[:, 0]


def views(wm, distance, clips, paths_of, start_of=lambda picture: picture):
    """The view imagined 1, 2 and 4 s along every path of paths_of(clip index) (a path of None = no motion), from
    start_of(frame 0) -> pictures [clips * horizons * paths, 3, 224, 224], their LPIPS against the recorded frame
    [clips, horizons, paths]. Every path of a clip starts from the same noise."""
    first, real, action, ticks, noise = [], [], [], [], []
    g = torch.Generator().manual_seed(0)
    for c, r in enumerate(clips):
        frames = scenarios.frames_of(r)
        start = start_of(prepare(frames[0]))
        for t in HORIZONS:
            same = torch.randn(4, 28, 28, generator=g)
            for p in paths_of(c):
                first.append(start); real.append(prepare(frames[t])); noise.append(same); ticks.append(t)
                action.append(action_of(p, t, r['source']))
    torch.manual_seed(0)
    pictures = imagine(wm, torch.stack(first), torch.tensor(action), torch.tensor(ticks), torch.stack(noise))
    real = torch.stack(real)
    with torch.no_grad():
        far = torch.cat([distance(pictures[i:i + 512].to(DEVICE), real[i:i + 512].to(DEVICE)).flatten().cpu() for i in range(0, len(real), 512)]).numpy()
    return pictures, far.reshape(len(clips), len(HORIZONS), -1)


@torch.no_grad()
def instruction_match(pictures, owner, sentences):
    """SigLIP 2 cosine similarity of every picture [n, 3, 224, 224] in [-1, 1] with sentences[owner[i]] (cut at 64 tokens)."""
    from transformers import AutoModel, AutoProcessor
    name = 'google/siglip2-large-patch16-256'
    model, pre = AutoModel.from_pretrained(name).to(DEVICE).eval(), AutoProcessor.from_pretrained(name)
    pooled = lambda o: F.normalize(getattr(o, 'pooler_output', o).float(), dim=-1)
    tokens = pre(text=[s.lower() for s in sentences], padding='max_length', max_length=64, truncation=True, return_tensors='pt').to(DEVICE)
    text = pooled(model.get_text_features(**tokens))
    image = torch.cat([pooled(model.get_image_features(pixel_values=F.interpolate(pictures[i:i + 256].to(DEVICE), size=256, mode='bicubic')))
                       for i in range(0, len(pictures), 256)])          # SigLIP also scales pixels to [-1, 1]
    return (image * text[torch.as_tensor(owner, device=DEVICE)]).sum(-1).cpu().numpy()


def choose(wm, distance, clips, run, k):
    """Per clip: the k candidates, their official score, and the two world-model readings of each (mean over HORIZONS):
    LPIPS of the imagined view against the recorded frame, and SigLIP 2 match of the imagined view with the instruction."""
    rows = [{'record': r, 'paths': candidates_of(r, run, k)} for r in clips]
    for row in rows:
        row['score'] = scores_of(row['record'], row['paths'])
        assert abs(row['score'][0] - row['record']['CMM_score']) < 1e-9, row['record']['id']       # candidate 0 is the head's decision
    pictures, far = views(wm, distance, clips, lambda c: rows[c]['paths'])
    match = instruction_match(pictures, np.repeat(np.arange(len(clips)), len(HORIZONS) * k), [data.load(r['split']).instruction[r['episode']] for r in clips])
    for c, row in enumerate(rows):
        row['lpips'], row['match'] = far[c].mean(0), match.reshape(len(clips), len(HORIZONS), k)[c].mean(0)
    return rows


def chosen_scores(row):
    """Official score of the path each selector submits for this clip, in the order of SELECTORS."""
    s = row['score']
    return [s.mean(), s[0], s[row['match'].argmax()], s[row['lpips'].argmin()], s.max()]


def selection_table(rows):
    out = {}
    for group in data.SOURCES + ('valid', 'all'):
        part = [row for row in rows if group == 'all' or row['record']['source'] == group or (group == 'valid' and row['record']['source'] in VALID)]
        scores = 100 * np.array([chosen_scores(row) for row in part])
        out[group] = {'clips': len(part), **dict(zip(SELECTORS, scores.mean(0).tolist()))}
        for name, column in (('WM + instruction', 2), ('WM + goal picture', 3)):
            gain = scores[:, column] - scores[:, 1]
            out[group][f'{name}: decision changed'], out[group][f'{name}: better'], out[group][f'{name}: worse'] = (float(np.mean(x)) for x in (gain != 0, gain > 0, gain < 0))
        print(f'{group:10s} {len(part):3d} clips  ' + '  '.join(f'{name} {out[group][name]:.1f}' for name in SELECTORS)
              + f"  goal picture: better on {out[group]['WM + goal picture: better']:.2f}, worse on {out[group]['WM + goal picture: worse']:.2f}"
              + f"  instruction: better on {out[group]['WM + instruction: better']:.2f}, worse on {out[group]['WM + instruction: worse']:.2f}", flush=True)
    return out


def selection_figure(result, k):
    """docs/imagine_select.png from the selection table."""
    labels = {'huron': 'HuRoN', 'recon': 'RECON', 'scand': 'SCAND', 'valid': 'HuRoN + RECON + SCAND (world model is a valid judge)',
              'tartan': 'TartanDrive (weak judge)', 'gostanford': 'GoStanford (unseen by the world model)', 'all': 'all five sources'}
    scenarios.bars('imagine_select', f'Official score when the world model (WM) chooses among {k} candidate paths of the CMM head', list(labels.values()),
                   {name: [result[s][name] for s in labels] for name in SELECTORS},
                   'The goal picture is the recorded future frame: not available in the test, so that bar is an upper reference, not a method.',
                   hues=['#a8a8a8', scenarios.COLOR['CMM'], '#c2428a', CHOICE, scenarios.INK])


# ---- robustness: the same test when frame 0 is corrupted, for the head and for the world model alike ----

CONDITIONS = {'clean': 'clean', 'Gaussian noise (sigma 25)': 'noise σ 25', 'JPEG quality 10': 'JPEG quality 10'}     # the weak points of README section 7.2
GROUPS = {'valid': 'HuRoN + RECON + SCAND', 'tartan': 'TartanDrive', 'gostanford': 'GoStanford', 'all': 'all five sources'}
ROBUST = ("head's decision", 'WM + goal picture', 'head trained with corrupted pictures', 'best of the candidates')
AUGMENTED = '#1a9f77'                    # the head trained with corrupted pictures, as in docs/robustness_aug.png


def corrupted_start(condition):
    """The condition's corruption (robust.PICTURE) on the world model's own input picture [3, 224, 224] in [-1, 1]."""
    return lambda x: x if condition == 'clean' else robust.PICTURE[condition](((x[None] + 1) * 127.5).round().byte())[0].float() / 127.5 - 1


@torch.no_grad()
def decisions(models, clips, k):
    """Per run and clip, from the pictures `features` serves right now: the run's decision over 64 samples, then
    k - 1 other samples of that belief."""
    out = {}
    for run, (model, catalog, context_of) in models.items():
        torch.manual_seed(0)
        out[run] = [None] * len(clips)
        for name in robust.SPLITS:
            index = [c for c, r in enumerate(clips) if r['split'] == name]
            context = context_of(name)
            for start in range(0, len(index), 96):
                part = index[start:start + 96]
                poses, count = decide.candidates(model, catalog, context.batch(torch.as_tensor([clips[c]['episode'] for c in part], device=DEVICE)), 64)
                best, n = decide.pick(poses, count, 'smooth')
                smooth = decide.heading_variants(poses, count)[0][:, 3 * count.shape[1]:].double().cpu().numpy()
                for j, c in enumerate(part):
                    out[run][c] = decision_first(best[j, :n[j]].double().cpu().numpy(), smooth[j], count[j].cpu().numpy(), k)
    return out


def robust_report(wm, distance, clips, runs, k):
    """docs/imagine_robust.json, .png and .gif: with frame 0 clean, noisy or JPEG-compressed for the head and the world
    model alike, (a) is the world model still a judge (recorded path against no motion), (b) the score of the head's
    decision, of the world model's choice among its k candidates by a clean goal picture, and of the decision of the
    head trained with corrupted pictures. runs = (head, head trained with corrupted pictures)."""
    clean = {'pixels': {s: features.pixels(s) for s in robust.SPLITS}, 'texts': {s: features.texts(s) for s in robust.SPLITS}}
    models = {run: load_run(run) for run in runs}
    result, kept = {}, {}
    for condition in CONDITIONS:
        if condition == 'clean':
            paths = decisions(models, clips, k)
        else:
            with robust.corrupted('picture', robust.PICTURE[condition], clean):
                paths = decisions(models, clips, k)
        head, sturdy = (paths[run] for run in runs)
        score = np.array([scores_of(r, p) for r, p in zip(clips, head)])                       # [clips, k]
        other = np.array([scores_of(r, p[:1])[0] for r, p in zip(clips, sturdy)])
        far = views(wm, distance, clips, lambda c: head[c] + [clips[c]['truth'], None], corrupted_start(condition))[1].mean(1)   # [clips, k + 2]
        vote = score[np.arange(len(clips)), far[:, :k].argmin(1)]
        result[condition], kept[condition] = {}, (head, sturdy, score, other)
        for group in GROUPS:
            rows = np.array([group == 'all' or r['source'] == group or (group == 'valid' and r['source'] in VALID) for r in clips])
            result[condition][group] = {'clips': int(rows.sum()), 'recorded path LPIPS': float(far[rows, k].mean()), 'no motion LPIPS': float(far[rows, k + 1].mean()),
                                        'recorded closer than no motion': float((far[rows, k] < far[rows, k + 1]).mean()),
                                        **{name: 100 * float(x[rows].mean()) for name, x in zip(ROBUST, (score[:, 0], vote, other, score.max(1)))},
                                        'random': 100 * float(score[rows].mean()), 'WM + goal picture: better': float((vote > score[:, 0])[rows].mean()),
                                        'WM + goal picture: worse': float((vote < score[:, 0])[rows].mean())}
            print(f'{condition:26s} {group:10s} ' + '  '.join(f'{name} {value:.2f}' if value < 1.5 else f'{name} {value:.1f}' for name, value in result[condition][group].items()), flush=True)
    noise = 'Gaussian noise (sigma 25)'
    head, sturdy, score, other = kept[noise]
    c = int(np.argmax(other - score[:, 0]))                           # under noise, where training with corrupted pictures gains most
    r = clips[c]
    film(wm, distance, 'imagine_robust', r, {'recorded path': r['truth'], 'CMM path': head[c][0], 'augmented CMM path': sturdy[c][0]},
         {'recorded path': scenarios.INK, 'CMM path': scenarios.COLOR['CMM'], 'augmented CMM path': AUGMENTED},
         notes={'CMM path': f'score {100 * score[c, 0]:.0f}', 'augmented CMM path': f'score {100 * other[c]:.0f}'}, start=corrupted_start(noise)(prepare(scenarios.frames_of(r)[0])))
    (scenarios.OUT / 'imagine_robust.json').write_text(json.dumps({
        'world_model': 'OpenNWM stage 2 (arXiv:2611.01844)', 'head': runs[0], 'head trained with corrupted pictures': runs[1], 'candidates': k,
        'note': 'frame 0 is corrupted for the head and for the world model; the goal pictures (recorded frames) stay clean; 64 samples, no mirrored view',
        'conditions': result, 'film': {'id': r['id'], 'source': r['source'], 'head_score': 100 * float(score[c, 0]), 'augmented_score': 100 * float(other[c])}}, indent=1))
    robust_figure(result, k)


def robust_figure(result, k):
    """docs/imagine_robust.png from the table of robust_report."""
    labels = [(condition, group) for group in ('valid', 'tartan', 'all') for condition in CONDITIONS]
    scenarios.bars('imagine_robust', f'Corrupted frame 0: the head, the world model (WM) choosing among its {k} candidates, and the retrained head',
                   [f'{GROUPS[group]} · {CONDITIONS[condition]}' for condition, group in labels],
                   {name: [result[condition][group][name] for condition, group in labels] for name in ROBUST},
                   'Frame 0 is corrupted for the head and for the world model alike; the goal picture stays clean and is not available in the test.',
                   hues=[scenarios.COLOR['CMM'], CHOICE, AUGMENTED, scenarios.INK])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cmm', default='c_mir')
    p.add_argument('--gru', default='c_gru')
    p.add_argument('--clips', type=int, default=48, help='clips per source; 0 skips both tables')
    p.add_argument('--films', nargs='*', default=['recon_1', 'gostanford_1', 'tartan_1'], help='scenario clips to film')
    p.add_argument('--select', type=int, default=8, help='candidates the world model chooses among; 0 skips that table')
    p.add_argument('--robust', action='store_true', help='only the corrupted-frame-0 test (docs/imagine_robust.*)')
    p.add_argument('--aug', default='c_aug', help='the head trained with corrupted pictures, for --robust')
    p.add_argument('--no-witness', action='store_true', help='skip the recorded / CMM / GRU / no-motion table (keep docs/imagine.json)')
    args = p.parse_args()
    records = scenarios.compare(args.cmm, args.gru)
    wm, distance = world_model(), lpips_distance()
    if args.robust:
        return robust_report(wm, distance, draw(records, args.clips), (args.cmm, args.aug), args.select)
    hues = {'recorded path': scenarios.INK, 'CMM path': scenarios.COLOR['CMM'], 'GRU path': scenarios.COLOR['GRU']}
    for name, r in scenarios.select(records):
        if name in args.films:
            film(wm, distance, f'imagine_{name}', r, {'recorded path': r['truth'], 'CMM path': r['CMM_path'], 'GRU path': r['GRU_path']}, hues,
                 notes={f'{k} path': f"score {100 * r[k + '_score']:.0f}" for k in ('CMM', 'GRU')})
    if not args.clips:
        return
    clips = draw(records, args.clips)
    if not args.no_witness:
        result = table(clips, measure(wm, clips))
        (scenarios.OUT / 'imagine.json').write_text(json.dumps({'world_model': 'OpenNWM stage 2 (arXiv:2611.01844)', 'metric': 'LPIPS (AlexNet), lower is closer',
                                                                'horizons_ticks': HORIZONS, 'cmm': args.cmm, 'gru': args.gru, 'sources': result}, indent=1))
        figure(result)
    if not args.select:
        return
    rows = choose(wm, distance, clips, args.cmm, args.select)
    result = selection_table(rows)
    hues = {'recorded path': scenarios.INK, "head's decision": scenarios.COLOR['CMM'], "world model's choice": CHOICE}
    gain = lambda row: row['score'][row['lpips'].argmin()] - row['score'][0]
    valid = [row for row in rows if row['record']['source'] in VALID]
    films = {}
    for name, row in (('imagine_choice', max(valid, key=gain)), ('imagine_choice_worse', min(valid, key=gain))):   # its best and its worst change of decision
        r, best = row['record'], int(row['lpips'].argmin())
        film(wm, distance, name, r, {'recorded path': r['truth'], "head's decision": row['paths'][0], "world model's choice": row['paths'][best]}, hues,
             faint=[q for j, q in enumerate(row['paths']) if j not in (0, best)],
             notes={"head's decision": f"score {100 * row['score'][0]:.0f}", "world model's choice": f"score {100 * row['score'][best]:.0f}"})
        films[name] = {'id': r['id'], 'source': r['source'], 'head_score': 100 * float(row['score'][0]), 'world_model_score': 100 * float(row['score'][best])}
        print(name, films[name], flush=True)
    (scenarios.OUT / 'imagine_select.json').write_text(json.dumps({
        'world_model': 'OpenNWM stage 2 (arXiv:2611.01844)', 'run': args.cmm, 'candidates': args.select, 'horizons_ticks': HORIZONS,
        'selectors': {'random': 'mean score of the candidates', "head's decision": 'candidate 0, the minimum-Bayes-risk decision over 64 samples',
                      'WM + instruction': 'highest SigLIP 2 match of the imagined views with the instruction (allowed inputs only)',
                      'WM + goal picture': 'lowest LPIPS of the imagined views against the recorded frames (uses held-out frames: upper reference)',
                      'best of the candidates': 'highest official score (upper bound of any selector)'},
        'groups': result, 'films': films,
        'clips': [{'id': row['record']['id'], 'source': row['record']['source'], **{name: row[name].tolist() for name in ('score', 'lpips', 'match')}} for row in rows]}, indent=1))
    selection_figure(result, args.select)


if __name__ == '__main__':
    main()
