"""Train and evaluate the temporal decision head on cached backbone tokens (everything on the GPU).

    python -m worldnav.train --name cmm_v1                 # dev: hold out val_seen and one TartanDrive fold
    python -m worldnav.train --name cmm_v1_all --fit all   # final: every released trajectory

Dev protocol. Train on `train` plus four of five TartanDrive folds of `val_unseen` (the training
split contains no TartanDrive); report on `val_seen` and on the held-out TartanDrive fold, and
combine them with the measured make-up of the test set (TEST_SHARE_TARTAN).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import json
import math
import time

import numpy as np
import torch

from worldnav import data, decide, frames, inputs, memory, metric, tokens, vlm
from worldnav.model import TemporalHead

DEVICE = torch.device('cuda')
RUNS = Path(os.environ.get('WORLDNAV_RUNS', data.ROOT / 'runs'))   # weights + sample caches
TEST_SHARE_TARTAN = 0.445         # measured with a domain probe on the test pictures


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--fit', default='dev', choices=('dev', 'all'))
    p.add_argument('--core', default='cmm', choices=('cmm', 'gru', 'prnn', 'stpn', 'ctm', 'pctm'), help='prnn, stpn, ctm, pctm: post-deadline comparison cores from SakanaAI/plastic-rnns')
    p.add_argument('--backbone', default='cached', choices=('cached', *vlm.MODELS))
    p.add_argument('--lr-backbone', type=float, default=1e-4)
    p.add_argument('--rank', type=int, default=32)
    p.add_argument('--scale', type=int, default=2, help='picture upscaling before the vision-language backbone')
    p.add_argument('--eval-every', type=int, default=4)
    p.add_argument('--oracle', default=None, choices=('end', 'dist'), help='DIAGNOSTIC ONLY: give the head the true end pose / distance as an input')
    p.add_argument('--grid', type=int, default=4, help='side of the pooled patch grid of the cached image encoders')
    p.add_argument('--fuse', type=int, default=0, help='transformer layers that fuse the context tokens before the head')
    p.add_argument('--ltm', type=int, default=0, help='long-term memory tokens read from the fused context (0 = all tokens)')
    p.add_argument('--contrastive', type=float, default=0.0, help='weight of the on-policy contrastive decision loss')
    p.add_argument('--video', type=float, default=0.0, help='weight of the video-synced self-supervision loss')
    p.add_argument('--hybrid', type=int, default=0, help='live backbone: also give the head the frozen encoder tokens')
    p.add_argument('--vlmfeat', type=int, default=0, help='add frozen Qwen3-VL joint picture+instruction features')
    p.add_argument('--depth', type=int, default=0, help='add frozen Depth Anything V2 disparity grids')
    p.add_argument('--grounding', type=int, default=0, help='add SigLIP2 text-to-patch grounding maps')
    p.add_argument('--handover', type=int, default=1, help='add the tracker end-point proposal token')
    p.add_argument('--memory', type=int, default=8, help='retrieved memory tokens per episode (0 = no retrieval)')
    p.add_argument('--augment', type=float, default=0.0, help='share of batches whose pictures are corrupted by robust.mixed (frozen encoders; retrieval tokens stay clean)')
    p.add_argument('--kenyon', type=int, default=0, help='post-deadline variant: the head reads the context through a mushroom-body sparse code (1), with active dendrites (2)')
    p.add_argument('--mirror', action='store_true', help='train on left-right mirrored episodes half of the time (live backbone only)')
    p.add_argument('--midway', type=float, default=0.0, help='share of training batches that start from an intermediate frame (live backbone only)')
    p.add_argument('--tartan-repeat', type=int, default=1, help='times a TartanDrive episode is seen per epoch (4%% of training, 44.5%% of test)')
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--weight-decay', type=float, default=0.05)
    p.add_argument('--d', type=int, default=384)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--candidates', type=int, default=64)
    p.add_argument('--eval-seen', type=int, default=800, help='val_seen trajectories scored during dev (0 = all)')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def truth(split, episodes):
    rows = torch.as_tensor(split.traj_index, device=DEVICE)[episodes]
    return torch.as_tensor(split.poses, device=DEVICE)[rows], torch.as_tensor(split.length, device=DEVICE)[rows]


def members_of(fit):
    """Trajectories the model may train on and remember: [(split, rows or None for all)]."""
    if fit == 'all':
        return [(n, None) for n in data.SPLITS]
    unseen = data.load('val_unseen')
    return [('train', None), ('val_unseen', np.flatnonzero(data.folds(unseen, 5) != 0))]


def oracle_group(split, kind):
    """Diagnostic input built from the truth: [trajectories, 1, F]."""
    poses, n = torch.as_tensor(split.poses, device=DEVICE), torch.as_tensor(split.length, device=DEVICE)
    end = poses[torch.arange(len(n), device=DEVICE), n - 1]
    dist = (poses[:, 1:, :2] - poses[:, :-1, :2]).norm(dim=-1).sum(1)
    lengths = torch.stack([dist, (n - 1) / 10] + ([end[:, 0], end[:, 1]] if kind == 'end' else []), -1)
    angles = torch.stack([end[:, 2].sin(), end[:, 2].cos()], -1) if kind == 'end' else lengths[:, :0]
    return torch.cat([lengths / 4, tokens.fourier(lengths), angles], -1)[:, None].half()


def build(fit, eval_seen, seed, load=inputs.load, k=8, mirror=False, oracle=None, hand=True, ground=False, vlmfeat=False, depth=False):
    """-> training (context, poses, counts) and a dict of held-out sets."""
    splits = {n: data.load(n) for n in data.SPLITS}
    ctx = {n: load(n) for n in data.SPLITS}
    bank = None
    if k:
        bank = memory.Bank(members_of(fit))
        for n in data.SPLITS:
            ctx[n].groups.append(memory.group(bank, n, k, mirror))
            ctx[n].per_image.append(True)
            if hand:
                ctx[n].groups.append(memory.handover_group(bank, n, mirror))
                ctx[n].per_image.append(True)
    if vlmfeat:
        from worldnav import vlm_features
        for n in data.SPLITS:
            ctx[n].groups.append(vlm_features.encode(n, mirror=mirror).to(DEVICE))
            ctx[n].per_image.append(False)
    if depth:
        from worldnav import depth as depth_module
        for n in data.SPLITS:
            ctx[n].groups.append(depth_module.encode(n, mirror).to(DEVICE))
            ctx[n].per_image.append(True)
    if ground:
        from worldnav import grounding
        for n in data.SPLITS:
            ctx[n].groups.append(grounding.group(n, inputs.picture_rows(n)))
            ctx[n].per_image.append(False)
    if oracle:
        for n in data.SPLITS:
            ctx[n].groups.append(oracle_group(splits[n], oracle))
            ctx[n].per_image.append(True)
    every = lambda n: torch.arange(len(splits[n]), device=DEVICE)
    fold = torch.as_tensor(data.folds(splits['val_unseen'], 5)[splits['val_unseen'].traj_index], device=DEVICE)
    if fit == 'all':
        use = {n: every(n) for n in data.SPLITS}
        held = {}
    else:
        use = {'train': every('train'), 'val_unseen': (fold != 0).nonzero().squeeze(1)}
        rng = np.random.default_rng(seed)
        seen = splits['val_seen']
        keep = np.sort(rng.choice(len(seen.traj_id), eval_seen, replace=False)) if eval_seen else np.arange(len(seen.traj_id))
        held = {'seen': ('val_seen', torch.as_tensor(np.flatnonzero(np.isin(seen.traj_index, keep)), device=DEVICE)),
                'tartan': ('val_unseen', (fold == 0).nonzero().squeeze(1))}
    exclude = os.environ.get('WORLDNAV_EXCLUDE')       # OOD analysis: train without one source (`worldnav.ood`)
    if exclude:
        assert fit == 'dev', 'WORLDNAV_EXCLUDE is a dev-protocol switch'
        gone = data.SOURCES.index(exclude)
        for n in list(use):
            source = torch.as_tensor(splits[n].source, device=DEVICE)[torch.as_tensor(splits[n].traj_index, device=DEVICE)[use[n]]]
            use[n] = use[n][source != gone]
            if not len(use[n]):
                del use[n]
    names = list(use)
    context = inputs.join([ctx[n] for n in names], [use[n] for n in names])
    poses, count = zip(*(truth(splits[n], use[n]) for n in names))
    held = {k: (inputs.join([ctx[n]], [e]), *truth(splits[n], e), splits[n], e) for k, (n, e) in held.items()}
    tartan = torch.cat([torch.as_tensor(splits[n].source == data.SOURCES.index('tartan'), device=DEVICE)[torch.as_tensor(splits[n].traj_index, device=DEVICE)[use[n]]] for n in names])
    poses = torch.cat(poses) * torch.tensor([1.0, -1.0, -1.0], device=DEVICE, dtype=poses[0].dtype) if mirror else torch.cat(poses)
    return context, poses, torch.cat(count), held, tartan, bank


@torch.no_grad()
def evaluate(model, catalog, held, n):
    """Exact official score of the decision, plus where the remaining loss sits."""
    model.eval()
    report = {}
    for name, (context, poses, count, split, episodes) in held.items():
        picked, picked_n, cand_scores, expected = [], [], [], []
        for start in range(0, len(context), 256):
            rows = torch.arange(start, min(start + 256, len(context)), device=DEVICE)
            chosen, chosen_n, (cand, cand_n) = decide.choose(model, catalog, context.batch(rows), n)
            picked.append(chosen); picked_n.append(chosen_n)
            expected.append(decide.expected_scores(chosen[:, None], chosen_n[:, None], cand, cand_n)[:, 0])
            cand_scores.append(decide.against_truth(cand, cand_n, poses[rows], count[rows]))
        cand_scores = torch.cat(cand_scores)
        exact = metric.score_pairs(torch.cat(picked).cpu().numpy(), torch.cat(picked_n).cpu().numpy(),
                                   poses.cpu().numpy(), count.cpu().numpy())
        summary = metric.summarize(exact)
        summary.update(
            sample=100 * cand_scores.mean().item(),              # a random candidate: quality of the distribution
            best=100 * cand_scores.max(1).values.mean().item(),  # best candidate: what a perfect decision would reach
            believed=100 * torch.cat(expected).mean().item(),    # what the head expected to score
            per_source={data.SOURCES[s]: 100 * float(exact[split.source[split.traj_index[episodes.cpu().numpy()]] == s, 0].mean())
                        for s in np.unique(split.source)})
        report[name] = summary
    if {'seen', 'tartan'} <= set(report):
        report['test_estimate'] = (1 - TEST_SHARE_TARTAN) * report['seen']['score'] + TEST_SHARE_TARTAN * report['tartan']['score']
    model.train()
    torch.cuda.empty_cache()
    return report


def show(report):
    for name in ('seen', 'tartan'):
        if name in report:
            r = report[name]
            print(f"  {name:6s} score {r['score']:.2f} | route {r['route']:.3f} heading {r['heading']:.3f} sr {r['sr']:.3f} "
                  f"ate {r['ate']:.2f} rpe {r['rpe']:.3f} | random candidate {r['sample']:.1f}, best candidate {r['best']:.1f}, "
                  f"believed {r['believed']:.1f} | " + ' '.join(f'{k} {v:.1f}' for k, v in r['per_source'].items()), flush=True)
    if 'test_estimate' in report:
        print(f"  test estimate {report['test_estimate']:.2f}", flush=True)


def contrastive_loss(model, catalog, groups, rows, answers, steps, poses, count, sub=32, k=8):
    """On-policy contrastive decision loss: the truth against the head's own samples, graded by the official score."""
    pick = torch.arange(min(sub, len(rows)), device=DEVICE)
    g = [x[pick] for x in groups]
    with torch.no_grad():
        model.eval()
        own, own_steps = model.sample(g, k)
        model.train()
        own_poses, own_count = catalog.render(own, own_steps)
        b = len(pick)
        graded = decide.against_truth(own_poses.view(b, k, *own_poses.shape[1:]), own_count.view(b, k),
                                      poses[rows[pick]], count[rows[pick]])
    target = torch.softmax(torch.cat([torch.ones(b, 1, device=DEVICE), graded], 1) / 0.05, -1)
    rep = lambda x: x.repeat_interleave(k, 0)
    lp_truth = model.sequence_logprob(g, answers[rows[pick]], steps[rows[pick]])
    lp_own = model.sequence_logprob([rep(x) for x in g], own, own_steps).view(b, k)
    logits = torch.cat([lp_truth[:, None], lp_own], 1) * 4.0
    return -(target * torch.log_softmax(logits, -1)).sum(-1).mean()


def main():
    args = parse()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    live = args.backbone != 'cached'
    frozen_grid = args.grid if args.hybrid else 0
    load = (lambda n: vlm.raw_context(vlm.MODELS[args.backbone], n, args.scale, frozen_grid=frozen_grid)) if live else (lambda n: inputs.load(n, args.grid))
    context, poses, count, held, tartan, bank = build(args.fit, args.eval_seen, args.seed, load, args.memory, oracle=args.oracle, hand=bool(args.handover), ground=bool(args.grounding), vlmfeat=bool(args.vlmfeat), depth=bool(args.depth))
    pool = torch.cat([torch.arange(len(context), device=DEVICE)] + [tartan.nonzero().squeeze(1)] * (args.tartan_repeat - 1))
    backbone = vlm.Backbone(vlm.MODELS[args.backbone], rank=args.rank, scale=args.scale).to(DEVICE) if live else None
    def groups_of(rows, source=None):
        raw = (source or context).batch(rows)
        return backbone(*raw[:3]) + raw[3:] if live else raw

    head_shape = backbone.shape + [(g.shape[1], g.shape[2]) for g in context.groups[3:]] if live else context.shape
    if live:
        held = {k: (vlm.Live(v[0], backbone), *v[1:]) for k, v in held.items()}
    catalog = tokens.Catalog.fit(poses, count)
    answers, _ = catalog.encode(poses, count)
    steps = count - 1
    if args.mirror:
        mirrored_load = (lambda n: vlm.raw_context(vlm.MODELS[args.backbone], n, args.scale, True, frozen_grid)) if live else (lambda n: inputs.load(n, args.grid, True))
        twin, twin_poses, *_ = build(args.fit, args.eval_seen, args.seed, mirrored_load, args.memory, True, hand=bool(args.handover), vlmfeat=bool(args.vlmfeat), depth=bool(args.depth))
        twin_answers, _ = catalog.encode(twin_poses, count)
    noisy = {}
    if args.augment:
        from worldnav import robust
        for flip in ((False, True) if args.mirror else (False,)):
            noisy[flip] = build(args.fit, args.eval_seen, args.seed, lambda n, flip=flip: robust.augmented_load(n, args.grid, flip), args.memory, flip,
                                hand=bool(args.handover), vlmfeat=bool(args.vlmfeat), depth=bool(args.depth))[0]
    midway = None
    if args.midway > 0 and not live:
        text = {n: [g for g, shared in zip(c.groups, c.per_image) if not shared] for n, c in ((n, inputs.load(n, args.grid)) for n, _ in members_of(args.fit))}
        midway = frames.MidwayCached(bank, members_of(args.fit), text, catalog, args.memory, args.tartan_repeat, args.fit, hand=bool(args.handover))
        print(f'midway examples: {midway.count} frames', flush=True)
    elif args.midway > 0:
        prompts = {flip: {n: tuple(t.to(DEVICE) for t in vlm.tokenize(vlm.MODELS[args.backbone], n, args.scale, flip)) for n, _ in members_of(args.fit)}
                   for flip in ((False, True) if args.mirror else (False,))}
        midway = frames.Midway(bank, members_of(args.fit), prompts, catalog, args.memory, args.tartan_repeat, args.mirror)
        print(f'midway examples: {midway.count} frames', flush=True)
    model = TemporalHead(head_shape, catalog.centers, d=args.d, dropout=args.dropout,
                         core=args.core, layers=args.layers, fuse=args.fuse, ltm=args.ltm, kenyon=args.kenyon).to(DEVICE)
    with torch.no_grad():
        model.loss(groups_of(torch.arange(2, device=DEVICE)), answers[:2], steps[:2])           # materialise lazy layers
    video_frames = frame_row = None
    if args.video:
        from worldnav import verifier
        tables, rows_of, offset = [], [], 0
        for n, rows in members_of(args.fit):
            split = data.load(n)
            tables.append(verifier.trajectory_frames(n))
            use_rows = np.arange(len(split.traj_id)) if rows is None else rows
            rows_of.append(torch.as_tensor(split.traj_index[np.isin(split.traj_index, use_rows)] + offset, device=DEVICE))
            offset += len(split.traj_id)
        video_frames, frame_row = torch.cat(tables), torch.cat(rows_of)
    print(f'{args.name}: {len(context)} training episodes, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, core={args.core}', flush=True)
    params = [{'params': list(model.parameters()), 'lr': args.lr}]
    if live:
        adapters = [p for n, p in backbone.named_parameters() if p.requires_grad and n.startswith('vlm.')]
        reader = [p for n, p in backbone.named_parameters() if p.requires_grad and not n.startswith('vlm.')]
        params += [{'params': adapters, 'lr': args.lr_backbone}, {'params': reader, 'lr': args.lr}]
        print(f'backbone {args.backbone}: {sum(p.numel() for p in adapters) / 1e6:.1f}M adapter parameters', flush=True)
    optim = torch.optim.AdamW(params, weight_decay=args.weight_decay)
    trainable = [p for g in params for p in g['params']]
    per_epoch = int(len(pool) // args.batch / (1 - args.midway))      # an epoch still shows every episode once
    total = args.epochs * per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda s: min(1.0, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    start, history = time.time(), []
    for epoch in range(args.epochs):
        order = pool[torch.randperm(len(pool), device=DEVICE)]
        if live:                                                   # batches of similar prompt length waste less padding
            sizes = context.groups[2][order].sum(1)
            chunks = [c[sizes[s:s + len(c)].argsort()] for s in range(0, len(order), 100 * args.batch) for c in [order[s:s + 100 * args.batch]]]
            batches = [b for c in chunks for b in c.split(args.batch) if len(b) == args.batch]
            batches = [batches[j] for j in torch.randperm(len(batches)).tolist()]
        else:
            batches = list(order.split(args.batch))
        running, used = np.zeros(4), 0
        for i in range(per_epoch):
            flip = args.mirror and bool(torch.rand(()) < 0.5)
            dirty = bool(args.augment) and bool(torch.rand(()) < args.augment)
            if midway is not None and (torch.rand(()) < args.midway or used >= len(batches)):
                raw, mid_answers, mid_steps = midway.batch(args.batch, flip) if live else midway.batch(args.batch)
                loss, parts = model.loss(backbone(*raw[:3]) + raw[3:] if live else raw, mid_answers, mid_steps, midway=True)
                rows = None
            else:
                rows, used = batches[used % len(batches)], used + 1
            if rows is None:
                pass
            elif flip:
                loss, parts = model.loss(groups_of(rows, noisy[True] if dirty else twin), twin_answers[rows], steps[rows])
            else:
                groups = groups_of(rows, noisy[False] if dirty else None)
                loss, parts = model.loss(groups, answers[rows], steps[rows])
                if args.video:
                    loss = loss + args.video * model.video_loss(video_frames[frame_row[rows]], steps[rows])
                if args.contrastive:
                    loss = loss + args.contrastive * contrastive_loss(model, catalog, groups, rows, answers, steps, poses, count)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optim.step()
            sched.step()
            running += parts
            if live and i % 200 == 0:
                print(f'  step {i}/{per_epoch} {time.time() - start:.0f}s loss {loss.item():.3f}', flush=True)
        running /= per_epoch
        print(f'epoch {epoch + 1}/{args.epochs} {time.time() - start:.0f}s  nll stop {running[0]:.3f} length {running[1]:.3f} bend {running[2]:.3f} facing {running[3]:.3f}', flush=True)
        if held and ((epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs):
            report = evaluate(model, catalog, held, args.candidates)
            show(report)
            history.append({'epoch': epoch + 1, **report})
    torch.save({'model': model.state_dict(), 'catalog': catalog.state(), 'context_shape': head_shape,
                'backbone': backbone.trained_state() if live else None, 'args': vars(args)}, out / 'model.pt')
    (out / 'history.json').write_text(json.dumps(history, indent=1))


if __name__ == '__main__':
    main()
