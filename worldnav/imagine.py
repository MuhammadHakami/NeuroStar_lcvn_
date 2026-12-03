"""Post-deadline analysis with a pretrained action world model: imagine where a path leads, compare with the recording.

World model: OpenNWM (arXiv:2611.01844, CDiT-B/2, the released real-action stage-2 checkpoint), used as released:
the first frame repeated as its four context frames (its single-image mode), one jump per horizon conditioned on
the pose reached after t ticks (x forward and y left in units of the source's waypoint spacing, yaw in radians)
and on the relative time t/128, 250 DDPM steps.

    python -m worldnav.imagine --cmm c_mir --gru c_gru      # -> worldnav/docs/imagine.json, imagine.png, imagine_*.gif

For held-out clips of at least 17 poses (a seeded draw of --clips per source, one per trajectory) and the horizons
1 s, 2 s and 4 s, the world model imagines the view after following (a) the recorded path, (b) the CMM head's
path, (c) the GRU control's path, (d) no motion. Each picture is compared with the recorded frame by LPIPS
(AlexNet; lower = closer). (a) against (d) says whether the world model is a usable judge on that kind of scene;
(b) against (c) is the comparison of the two cores.

Analysis only. The world model was trained on the raw source datasets (RECON, HuRoN, SCAND, TartanDrive;
GoStanford is held out by its authors), so under rule 4 it must not feed a submitted model, and it does not.

Setup (nothing in the submission needs it, so it is not in requirements.txt):
    git clone https://github.com/OpenSpace-Lab/OpenNWM external/opennwm
    hf download LittleB0sS/OpenNWM opennwm-nav15-stage2-joint100k.pth.tar configs/opennwm-nav15-stage2.yaml --local-dir ~/.cache/worldnav/opennwm
    uv pip install --no-deps --target external/pydeps diffusers lpips
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from worldnav import data, scenarios
from worldnav.predict import DEVICE

NWM = data.ROOT / 'external/opennwm/nwm'
WEIGHTS = Path.home() / '.cache/worldnav/opennwm'
SPACING = {'recon': 0.25, 'huron': 0.255, 'scand': 0.38, 'tartan': 0.72, 'gostanford': 0.12}   # metres per 4 Hz frame, from the checkpoint's config
HORIZONS = (4, 8, 16)                    # ticks; our clips step at about 4 Hz (median step per source matches SPACING, TartanDrive excepted)
PATHS = {'recorded': 'truth', 'CMM': 'CMM_path', 'GRU': 'GRU_path', 'no motion': None}
HUES = [scenarios.INK, scenarios.COLOR['CMM'], scenarios.COLOR['GRU'], '#a8a8a8']
BATCH = 256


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


def measure(wm, clips):
    import lpips
    distance = lpips.LPIPS(net='alex', verbose=False).to(DEVICE)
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


def film(wm, name, r):
    """GIF: the recorded frames next to what the world model imagines along the recorded, CMM and GRU paths, tick by tick."""
    frames = scenarios.frames_of(r)
    ticks = list(range(1, len(frames)))
    names = [n for n in PATHS if n != 'no motion']
    same = torch.randn(4, 28, 28, generator=torch.Generator().manual_seed(0))
    action = [action_of(r[PATHS[n]], t, r['source']) for n in names for t in ticks]
    torch.manual_seed(0)
    pictures = imagine(wm, prepare(frames[0]).expand(len(action), -1, -1, -1), torch.tensor(action), torch.tensor(ticks * len(names)), same.expand(len(action), -1, -1, -1))
    as_image = lambda x: Image.fromarray(((x.permute(1, 2, 0).numpy() + 1) * 127.5).round().astype(np.uint8)).resize((180, 180), Image.BICUBIC)
    titles = ['recorded frame (never seen)'] + [f'imagined along the {n} path' for n in names]
    out = []
    for i, t in enumerate(ticks):
        im = Image.new('RGB', (780, 240), scenarios.SURFACE)
        d = ImageDraw.Draw(im)
        for j, title in enumerate(titles):
            x = 12 + 192 * j
            hue = scenarios.COLOR[names[j - 1]] if j else scenarios.MUTED
            d.rectangle([x, 26, x + 179, 30], fill=hue)                 # a wide bar: small swatches lose their hue in the GIF palette
            d.text((x, 8), title.replace('imagined along the ', 'imagined: ') if j else title, font=scenarios.ImageFont.truetype(scenarios.FONT.format(''), 11), fill=scenarios.INK)
            stopped = j and t >= len(r[PATHS[names[j - 1]]])
            im.paste(as_image(prepare(frames[t])) if j == 0 else as_image(pictures[(j - 1) * len(ticks) + i]), (x, 32))
            if stopped:
                d.text((x, 216), 'stopped', font=scenarios.ImageFont.truetype(scenarios.FONT.format(''), 11), fill=scenarios.MUTED)
        d.text((12 + 192 * 0, 216), f'tick {t} of {len(frames) - 1}', font=scenarios.ImageFont.truetype(scenarios.FONT.format(''), 11), fill=scenarios.MUTED)
        out.append(im.quantize(colors=255, method=Image.MEDIANCUT, dither=Image.NONE))
    out[0].save(scenarios.OUT / f'{name}.gif', save_all=True, append_images=out[1:] + [out[-1]] * 6, duration=260, loop=0, optimize=True)


def figure(result):
    """docs/imagine.png from the per-source table."""
    labels = {'huron': 'HuRoN', 'recon': 'RECON', 'gostanford': 'GoStanford (unseen by the world model)', 'scand': 'SCAND', 'tartan': 'TartanDrive'}
    scenarios.bars('imagine', 'How far the imagined view is from the recorded one (LPIPS, lower = closer)', list(labels.values()),
                   {f'{name} path' if name != 'no motion' else name: [result[s][name]['mean'] for s in labels] for name in PATHS},
                   'OpenNWM imagines the view 1, 2 and 4 s ahead from frame 0 and a path; mean over the three horizons.', top=0.9, hues=HUES, fmt='{:.3f}')



def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cmm', default='c_mir')
    p.add_argument('--gru', default='c_gru')
    p.add_argument('--clips', type=int, default=48, help='clips per source')
    p.add_argument('--films', nargs='*', default=['recon_1', 'gostanford_1', 'tartan_1'], help='scenario clips to film')
    args = p.parse_args()
    records = scenarios.compare(args.cmm, args.gru)
    wm = world_model()
    for name, r in scenarios.select(records):
        if name in args.films:
            film(wm, f'imagine_{name}', r)
    if not args.clips:                   # films only
        return
    clips = draw(records, args.clips)
    result = table(clips, measure(wm, clips))
    (scenarios.OUT / 'imagine.json').write_text(json.dumps({'world_model': 'OpenNWM stage 2 (arXiv:2611.01844)', 'metric': 'LPIPS (AlexNet), lower is closer',
                                                            'horizons_ticks': HORIZONS, 'cmm': args.cmm, 'gru': args.gru, 'sources': result}, indent=1))
    figure(result)

if __name__ == '__main__':
    main()
