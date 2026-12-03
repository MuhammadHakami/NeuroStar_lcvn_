"""Input/output breakdown of a run's held-out score by what the retrieval memory (the tracker) delivered.

For each held-out episode, using the recording's segment order (ids), the tracker's job is:
  had   : the previous segment (ends where I start) is in the memory bank
  found : retrieval put that segment's last frame first
  next  : the next segment (starts where I end) is also in the bank -> my end point is knowable
Then the exact official score of the run's decision is reported per group.

    python -m worldnav.diagnose mem_v1
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from worldnav import data, decide, memory, metric, train

DEVICE = torch.device('cuda')


order_key = memory.order_key


def tracker_state(query_split, bank_members):
    bank = memory.Bank(bank_members)
    table = {}
    for name, rows in bank_members:
        split = data.load(name)
        rows = np.arange(len(split.traj_id)) if rows is None else rows
        for r in rows:
            table[order_key(split.traj_id[r], split.source[r])] = bank.segment_of[name][r]
    seg, idx, length = bank.seg.cpu().numpy(), bank.index.cpu().numpy(), bank.length.cpu().numpy()
    last_frame = {s: f for f, (s, i) in enumerate(zip(seg, idx)) if i == length[s] - 1}
    q = torch.cat([memory.query_descriptors(query_split.name), memory.query_thumbs(query_split.name)], 1)
    own = bank.segment_of.get(query_split.name)
    exclude = torch.as_tensor(own if own is not None else np.full(len(q), -1), device=DEVICE)
    top = []
    for s in range(0, len(q), 512):
        sim = (q[s:s + 512] @ bank.feat.T).float()
        sim = sim.masked_fill(bank.seg[None] == exclude[s:s + 512, None], -1)
        top.append(sim.argmax(1).cpu())
    top = torch.cat(top).numpy()
    had, found, nxt = (np.zeros(len(q), bool) for _ in range(3))
    for r, tid in enumerate(query_split.traj_id):
        rec, i = order_key(tid, query_split.source[r])
        prev = table.get((rec, i - 1))
        had[r] = prev is not None
        found[r] = had[r] and top[r] == last_frame[prev]
        nxt[r] = (rec, i + 1) in table
    return had, found, nxt


def main(run):
    unseen = data.load('val_unseen')
    fold = data.folds(unseen, 5)
    for name, members, keep_traj in (('val_seen', train.members_of('dev'), None),
                                     ('val_unseen', train.members_of('dev'), np.flatnonzero(fold == 0))):
        split = data.load(name)
        had, found, nxt = tracker_state(split, members)
        poses, count = torch.load(data.ROOT / 'runs' / run / f'samples_{name}_64.pt')
        chosen, chosen_n = [], []
        for s in range(0, len(poses), 512):
            p, c = decide.pick(poses[s:s + 512].to(DEVICE), count[s:s + 512].to(DEVICE))
            chosen.append(p.cpu()); chosen_n.append(c.cpu())
        chosen, chosen_n = torch.cat(chosen).double().numpy(), torch.cat(chosen_n).numpy()
        episodes = np.arange(len(split)) if keep_traj is None else np.flatnonzero(np.isin(split.traj_index, keep_traj))
        ti = split.traj_index[episodes]
        rows = metric.score_pairs(chosen[episodes], chosen_n[episodes], split.poses[ti], split.length[ti])
        print(f'== {run} on {name} held-out ({len(episodes)} episodes): score {100 * rows[:, 0].mean():.2f}')
        groups = {'end knowable & tracker found it': found[ti] & nxt[ti],
                  'end knowable, tracker missed': had[ti] & ~found[ti] & nxt[ti],
                  'only previous segment in bank': had[ti] & ~nxt[ti],
                  'only next segment in bank': ~had[ti] & nxt[ti],
                  'no neighbour in bank': ~had[ti] & ~nxt[ti]}
        for label, m in groups.items():
            parts = ' '.join(f'{data.SOURCES[s][:5]} {100 * rows[m & (split.source[ti] == s), 0].mean():5.1f}({(m & (split.source[ti] == s)).sum()})'
                             for s in np.unique(split.source[ti]) if (m & (split.source[ti] == s)).any())
            print(f'  {label:34s} share {m.mean():.2f}  score {100 * rows[m, 0].mean():5.1f} | {parts}')


if __name__ == '__main__':
    main(sys.argv[1])
