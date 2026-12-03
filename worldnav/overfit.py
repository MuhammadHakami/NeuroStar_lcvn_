"""Capacity check: can the head memorise one stratified batch to the renderer's ceiling?

    python -m worldnav.overfit --size 256 --steps 1500

Trains on one fixed batch (equal share per data source) with no regularisation and scores the
same episodes with the exact official metric. Reaching ~98.4 (render(encode(truth))) means the
inputs -> head -> renderer -> decision path has the bandwidth to express every trajectory.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from worldnav import data, decide, metric, tokens, train
from worldnav.model import TemporalHead

DEVICE = torch.device('cuda')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--steps', type=int, default=1500)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    context, poses, count, _, tartan, _ = train.build('dev', 0, args.seed)
    # equal share per source among training episodes
    source = torch.full((len(context),), -1, device=DEVICE)
    offset = 0
    for name, rows in train.members_of('dev'):
        split = data.load(name)
        rows = np.arange(len(split.traj_id)) if rows is None else rows
        eps = np.flatnonzero(np.isin(split.traj_index, rows))
        source[offset:offset + len(eps)] = torch.as_tensor(split.source[split.traj_index[eps]], device=DEVICE)
        offset += len(eps)
    rng = np.random.default_rng(args.seed)
    kinds = torch.unique(source).tolist()
    batch = torch.as_tensor(np.concatenate([rng.choice(torch.nonzero(source == k).squeeze(1).cpu().numpy(), args.size // len(kinds), replace=False)
                                            for k in kinds]), device=DEVICE)
    catalog = tokens.Catalog.fit(poses, count)
    answers, _ = catalog.encode(poses, count)
    steps = count - 1
    model = TemporalHead(context.shape, catalog.centers, dropout=0.0).to(DEVICE)
    groups = context.batch(batch)
    with torch.no_grad():
        model.loss(groups, answers[batch], steps[batch])
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    start = time.time()
    truth_p, truth_n = poses[batch].double().cpu().numpy(), count[batch].cpu().numpy()
    ceiling = metric.summarize(metric.score_pairs(*[x.double().cpu().numpy() if x.is_floating_point() else x.cpu().numpy()
                                                    for x in catalog.render(answers[batch], steps[batch])], truth_p, truth_n))['score']
    print(f'{len(batch)} episodes from sources {[data.SOURCES[k] for k in kinds]}; renderer ceiling on them {ceiling:.2f}', flush=True)
    for step in range(1, args.steps + 1):
        loss, parts = model.loss(groups, answers[batch], steps[batch])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        if step % 250 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                greedy_p, greedy_n = catalog.render(*model.sample(groups, 1, greedy=True))
                chosen_p, chosen_n, _ = decide.choose(model, catalog, groups, 64)
            model.train()
            g = metric.summarize(metric.score_pairs(greedy_p.double().cpu().numpy(), greedy_n.cpu().numpy(), truth_p, truth_n))
            c = metric.summarize(metric.score_pairs(chosen_p.double().cpu().numpy(), chosen_n.cpu().numpy(), truth_p, truth_n))
            print(f'step {step} {time.time() - start:.0f}s nll {loss.item():.3f} (stop {parts[0]:.3f} length {parts[1]:.3f} bend {parts[2]:.3f} facing {parts[3]:.3f})'
                  f' | greedy score {g["score"]:.2f} | decision score {c["score"]:.2f} route {c["route"]:.3f} heading {c["heading"]:.3f} sr {c["sr"]:.3f}', flush=True)


if __name__ == '__main__':
    main()
