"""Sample trajectories from trained runs, decide, and write submission files.

    python -m worldnav.predict --runs qwen_all --splits test                  # -> runs/qwen_all/test.zip
    python -m worldnav.predict --runs a_all b_all --splits test --tta         # pooled belief of two runs
    python -m worldnav.predict --runs dev_run --score                         # held-out score of a dev run

Each episode is decided from its own picture and instruction only. Several runs (and, with --tta,
the left-right mirrored view of the same episode) each contribute samples to one belief; the
decision is then taken once on the pooled samples.
"""

from __future__ import annotations

import argparse
import os
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

from worldnav import data, decide, features, inputs, memory, metric, tokens, train
from worldnav.model import TemporalHead

DEVICE = torch.device('cuda')
RUNS = Path(os.environ.get('WORLDNAV_RUNS', data.ROOT / 'runs'))   # weights + sample caches


def load_run(name):
    """-> (head, catalog, context_of) where context_of(split, mirror) yields head-ready context batches."""
    state = torch.load(RUNS / name / 'model.pt', map_location=DEVICE)
    catalog = tokens.Catalog.load(state['catalog'], DEVICE)
    args = state['args']
    model = TemporalHead(state['context_shape'], catalog.centers, d=args['d'], dropout=args['dropout'], core=args['core'],
                         layers=args['layers'], fuse=args.get('fuse', 0), ltm=args.get('ltm', 0), kenyon=args.get('kenyon', 0)).to(DEVICE)
    bank = memory.Bank(train.members_of(args['fit'])) if args.get('memory') else None
    backbone = None
    if state.get('backbone') is not None:
        from worldnav import vlm

        backbone = vlm.Backbone(vlm.MODELS[args['backbone']], rank=args['rank'], scale=args['scale']).to(DEVICE).eval()
        missing = backbone.load_state_dict(state['backbone'], strict=False)
        assert not missing.unexpected_keys and all(k.startswith('vlm.') and 'lora_' not in k for k in missing.missing_keys)

    def context_of(split, mirror=False):
        if backbone is None:
            context = inputs.load(split, args.get('grid', 4), mirror)
        else:
            context = vlm.raw_context(vlm.MODELS[args['backbone']], split, args['scale'], mirror, args.get('grid', 4) if args.get('hybrid') else 0)
        if bank is not None:
            context.groups.append(memory.group(bank, split, args['memory'], mirror))
            context.per_image.append(True)
            if args.get('handover'):
                context.groups.append(memory.handover_group(bank, split, mirror))
                context.per_image.append(True)
        if args.get('vlmfeat'):
            from worldnav import vlm_features
            context.groups.append(vlm_features.encode(split, mirror=mirror).to(DEVICE))
            context.per_image.append(False)
        if args.get('depth'):
            from worldnav import depth
            context.groups.append(depth.encode(split, mirror).to(DEVICE))
            context.per_image.append(True)
        if args.get('grounding'):
            from worldnav import grounding
            context.groups.append(grounding.group(split, inputs.picture_rows(split)))
            context.per_image.append(False)
        return context if backbone is None else vlm.Live(context, backbone)

    model.sample(context_of('val_unseen').batch(torch.arange(1, device=DEVICE)), 1)      # materialise lazy layers
    gaps = model.load_state_dict(state['model'], strict=False)       # runs from before midway examples lack that marker
    optional = {'midway', 'video_scale', 'frame_proj.weight', 'frame_proj.bias', 'tick_proj.weight', 'tick_proj.bias'}   # training-only parts
    assert not gaps.unexpected_keys and set(gaps.missing_keys) <= optional, gaps
    return model.eval(), catalog, context_of


@torch.no_grad()
def samples(run, split_name, n, tta=False, seed=0):
    """The run's belief for every episode of a split: poses [E, n, 65, 3], counts [E, n] (CPU), cached."""
    path = RUNS / run / f"samples_{split_name}_{n}{'_tta' if tta else ''}.pt"
    if path.exists():
        return torch.load(path)
    torch.manual_seed(seed)
    model, catalog, context_of = load_run(run)
    views = [(context_of(split_name), False)] + ([(context_of(split_name, True), True)] if tta else [])
    share = n // len(views)
    poses, count = [], []
    for start in range(0, len(views[0][0]), 96):
        rows = torch.arange(start, min(start + 96, len(views[0][0])), device=DEVICE)
        p, c = zip(*((decide.mirrored(x) if flip else x, y) for context, flip in views
                     for x, y in [decide.candidates(model, catalog, context.batch(rows), share)]))
        poses.append(torch.cat(p, 1).float().cpu()); count.append(torch.cat(c, 1).cpu())
    out = (torch.cat(poses), torch.cat(count))
    torch.save(out, path)
    del model
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def tartan_pictures(split_name, fit):
    """[episodes] bool: is the picture TartanDrive? A balanced linear probe on the frozen DINOv2 class token,
    fitted on the pictures the runs trained on (`fit`). Only the episode's own picture is read."""
    cls = lambda name: features.encode_image(inputs.IMAGE[0], name)['cls'].float().to(DEVICE)
    x, y = [], []
    for name, rows in train.members_of(fit):
        source = data.load(name).source
        rows = np.arange(len(source)) if rows is None else rows
        x.append(cls(name)[rows]); y.append(torch.as_tensor(source[rows] == data.SOURCES.index('tartan'), device=DEVICE))
    x, y = torch.cat(x), torch.cat(y)
    one = lambda z: torch.cat([z, torch.ones_like(z[:, :1])], 1).double()
    weight = torch.where(y, 0.5 / y.sum(), 0.5 / (~y).sum()).double()[:, None]
    gram = one(x).T @ (weight * one(x)) + 1e-4 * torch.eye(x.shape[1] + 1, device=DEVICE, dtype=torch.double)
    w = torch.linalg.solve(gram, one(x).T @ (weight * (2.0 * y[:, None].double() - 1)))
    return ((one(cls(split_name)) @ w)[:, 0] > 0)[inputs.picture_rows(split_name)].cpu()


@torch.no_grad()
def predict(runs, split_name, n, tta=False, headings='smooth', refs=None, counts=None, scales=(1.0,), clip_rule=False, tartan_runs=()):
    """Pool the beliefs of `runs` and decide -> (episode ids, poses [E, 65, 3], pose counts [E]).

    `tartan_runs` are extra members whose samples join the pool for TartanDrive pictures only.
    """
    ids = features.test_episodes()[0] if split_name == 'test' else data.load(split_name).episode_id
    # a run written as 'name:tta' contributes normal + mirrored-view samples; others follow --tta
    draw = lambda names, each: [samples(run.split(':')[0], split_name, c, tta or run.endswith(':tta')) for run, c in zip(names, each)]
    pooled = draw(runs, counts or [n] * len(runs))
    poses, count = torch.cat([p for p, _ in pooled], 1), torch.cat([c for _, c in pooled], 1)
    groups = [(torch.arange(len(ids)), poses, count)]
    if clip_rule or tartan_runs:                 # TartanDrive pictures get their own pool and clip-length rule
        fit = torch.load(RUNS / runs[0].split(':')[0] / 'model.pt', map_location='cpu', weights_only=False)['args']['fit']
        gate = tartan_pictures(split_name, fit).cpu()
        rows, rest = gate.nonzero()[:, 0], (~gate).nonzero()[:, 0]
        more = draw(tartan_runs, [n] * len(tartan_runs))
        tp, tc = torch.cat([poses[rows]] + [p[rows] for p, _ in more], 1), torch.cat([count[rows]] + [c[rows] for _, c in more], 1)
        if clip_rule:                            # the clip-length rule replaces the head's stop
            for start in range(0, len(rows), 256):
                p, c = decide.clip_rule(tp[start:start + 256].to(DEVICE), tc[start:start + 256].to(DEVICE))
                tp[start:start + 256], tc[start:start + 256] = p.cpu(), c.cpu()
        groups = [(rest, poses[rest], count[rest]), (rows, tp, tc)]
    chosen, chosen_n = [], []
    for _, gp, gc in groups:
        for start in range(0, len(gp), 512):
            p, c = decide.pick(gp[start:start + 512].to(DEVICE), gc[start:start + 512].to(DEVICE), headings, refs=refs, scales=scales)
            chosen.append(p.cpu()); chosen_n.append(c.cpu())
    order = torch.cat([rows for rows, _, _ in groups]).argsort()
    return ids, torch.cat(chosen)[order].numpy(), torch.cat(chosen_n)[order].numpy()


def write(path, split_name, ids, poses, count):
    episodes = []
    for episode, p, c in zip(ids, poses, count):
        acts = tokens.actions(p, int(c)) or [[0.0, 0.0, 0.0]]
        assert len(acts) <= tokens.MAX_STEPS and all((a[0] ** 2 + a[1] ** 2) ** 0.5 <= tokens.MAX_STEP_LENGTH for a in acts), episode
        episodes.append({'episode_id': episode, 'actions': acts})
    assert len({e['episode_id'] for e in episodes}) == len(episodes)
    path.write_text(json.dumps({'split': split_name, 'episodes': episodes}))


def held_out_score(runs, n, tta, headings, scales=(1.0,), refs=None, clip_rule=False, counts=None, tartan_runs=()):
    """Exact official score of dev runs on what they never saw: all of val_seen and TartanDrive fold 0."""
    report = {}
    for name, split_name in (('seen', 'val_seen'), ('tartan', 'val_unseen')):
        split = data.load(split_name)
        _, poses, count = predict(runs, split_name, n, tta, headings, refs, counts, scales, clip_rule, tartan_runs)
        keep = np.arange(len(split)) if name == 'seen' else np.flatnonzero(data.folds(split, 5)[split.traj_index] == 0)
        rows = metric.score_pairs(poses[keep], count[keep], split.poses[split.traj_index[keep]], split.length[split.traj_index[keep]])
        report[name] = metric.summarize(rows)
        source = split.source[split.traj_index[keep]]
        print(f"  {name:6s} " + ' '.join(f'{k} {v:.3f}' for k, v in report[name].items()) + ' | '
              + ' '.join(f'{data.SOURCES[s]} {100 * rows[source == s, 0].mean():.1f}' for s in np.unique(source)), flush=True)
    estimate = (1 - train.TEST_SHARE_TARTAN) * report['seen']['score'] + train.TEST_SHARE_TARTAN * report['tartan']['score']
    print(f'  test estimate {estimate:.2f}', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--splits', nargs='+', default=['test'])
    p.add_argument('--candidates', type=int, default=64, help='samples per run and episode')
    p.add_argument('--tta', action='store_true', help='half of the samples come from the mirrored view')
    p.add_argument('--headings', default='smooth', choices=('smooth', 'sampled', 'all'))
    p.add_argument('--refs', type=int, default=None, help='belief samples the expected score is averaged over (default: all)')
    p.add_argument('--counts', type=int, nargs='+', default=None, help='samples per run (default: --candidates for every run)')
    p.add_argument('--scales', type=float, nargs='+', default=[1.0], help='candidate path-length scales (belief unchanged)')
    p.add_argument('--clip-rule', action='store_true', help='TartanDrive pictures: end every path by the clip-length rule (decide.clip_rule)')
    p.add_argument('--tartan-runs', nargs='*', default=[], help='extra runs pooled for TartanDrive pictures only')
    p.add_argument('--score', action='store_true', help='report the held-out score of dev runs instead of writing files')
    args = p.parse_args()
    if args.score:
        print('+'.join(args.runs), f'(tta={args.tta}, headings={args.headings})')
        return held_out_score(args.runs, args.candidates, args.tta, args.headings, tuple(args.scales), args.refs, args.clip_rule, args.counts, args.tartan_runs)
    out = RUNS / '+'.join(args.runs + [f'td.{r}' for r in args.tartan_runs]).replace(':', '-')
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for split_name in args.splits:
        ids, poses, count = predict(args.runs, split_name, args.candidates, args.tta, args.headings, args.refs, args.counts, tuple(args.scales), args.clip_rule, args.tartan_runs)
        write(out / f'{split_name}.json', split_name, ids, poses, count)
        files.append(out / f'{split_name}.json')
    archive = out / ('test.zip' if args.splits == ['test'] else 'val.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, path.name)
    print('wrote', archive)


if __name__ == '__main__':
    main()
