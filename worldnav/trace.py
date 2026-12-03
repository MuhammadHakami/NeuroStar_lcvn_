"""Trace held-out episodes through every module and charge each lost point to one of them.

    python -m worldnav.trace c_mir          # a dev run: held-out val_seen + TartanDrive fold 0

Per episode (exact official metric unless noted):
  renderer  score of render(encode(truth)) against the truth: what the option catalogs can express
  belief    the head's 64 samples (+ mirrored view): best sample (GPU scorer), and where the true path
            length falls among the samples' lengths (calibration)
  head      teacher-forced NLL of the true answers per question (stop / length / bend / facing)
  decision  the submitted candidate, and what it would score with one aspect repaired from the truth:
            path length rescaled to the truth's, path rotated onto the truth's end direction, heading
            replaced by the truth's
  input     ANALYSIS ONLY: does the input carry the distance? log path length predicted by the 32 training
            episodes nearest in the head's input features (image class tokens + instruction embeddings)
"""

from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn.functional as F

from worldnav import data, decide, features, inputs, metric, predict, train

DEVICE = torch.device('cuda')


def path_length(poses, count):
    p = metric_pad(poses, count)
    return np.linalg.norm(np.diff(p[..., :2], axis=1), axis=-1).sum(1)


def metric_pad(poses, count):
    """Repeat each episode's last valid pose so padding adds no length."""
    p = np.array(poses, dtype=np.float64)
    t = np.arange(p.shape[1])[None, :, None]
    last = p[np.arange(len(p)), np.asarray(count) - 1][:, None]
    return np.where(t < np.asarray(count)[:, None, None], p, last)


def repaired(chosen, chosen_n, truth, truth_n, aspect):
    """The chosen trajectory with one aspect taken from the truth."""
    c, t = metric_pad(chosen, chosen_n), metric_pad(truth, truth_n)
    if aspect == 'length':
        scale = path_length(t, truth_n) / np.maximum(path_length(c, chosen_n), 1e-6)
        c[..., :2] *= scale[:, None, None]
    elif aspect == 'direction':
        ce, te = c[np.arange(len(c)), chosen_n - 1, :2], t[np.arange(len(t)), truth_n - 1, :2]
        turn = np.arctan2(te[:, 1], te[:, 0]) - np.arctan2(ce[:, 1], ce[:, 0])
        turn = np.where((np.linalg.norm(ce, axis=1) > 0.3) & (np.linalg.norm(te, axis=1) > 0.3), turn, 0.0)
        cs, sn = np.cos(turn)[:, None], np.sin(turn)[:, None]
        x, y = c[..., 0].copy(), c[..., 1].copy()
        c[..., 0], c[..., 1] = cs * x - sn * y, sn * x + cs * y
        c[..., 2] += turn[:, None]
    elif aspect == 'heading':                     # truth's heading profile resampled onto the chosen pose count
        for i in range(len(c)):
            src = np.linspace(0, 1, truth_n[i])
            c[i, :chosen_n[i], 2] = np.interp(np.linspace(0, 1, chosen_n[i]), src, t[i, :truth_n[i], 2])
    return c


@torch.no_grad()
def head_nll(model, catalog, context, rows, truth, truth_n):
    """Per-episode NLL of the true answers: [E, 4] (stop, length, bend, facing), teacher forced."""
    out = []
    for s in range(0, len(rows), 512):
        r = rows[s:s + 512]
        answers, _ = catalog.encode(truth[s:s + 512], truth_n[s:s + 512])
        answers = F.pad(answers, (0, 0, 0, 1))                   # the tick after the last step has no answer (masked)
        steps = truth_n[s:s + 512] - 1
        stop, logits = model(context.batch(r), answers, steps)
        at = torch.arange(stop.shape[1], device=DEVICE)[None]
        alive, last, moving = at <= steps[:, None], at == steps[:, None], at < steps[:, None]
        nll = [(F.binary_cross_entropy_with_logits(stop.float(), last.float(), reduction='none') * alive).sum(1)]
        for i, l in enumerate(logits):
            ce = F.cross_entropy(l.float().flatten(0, 1), answers[:, :stop.shape[1], i].flatten(), reduction='none').view(len(r), -1)
            nll.append((ce * moving).sum(1) / moving.sum(1).clamp_min(1))
        out.append(torch.stack(nll, 1).cpu())
    return torch.cat(out).numpy()


def knn_length(split_name, episodes, k=32):
    """ANALYSIS ONLY: log path length of the k most similar dev-training episodes (image + instruction features)."""
    def feats(name):
        img = features.encode_image(inputs.IMAGE[0], name)['cls'].float()
        txt = features.encode_text(inputs.TEXT[0], name)['mean'].float()
        rows = inputs.picture_rows(name).cpu()
        return torch.cat([F.normalize(img[rows], dim=-1), F.normalize(txt, dim=-1)], 1)
    bank, lengths = [], []
    for name, rows in train.members_of('dev'):
        split = data.load(name)
        keep = np.arange(len(split)) if rows is None else np.flatnonzero(np.isin(split.traj_index, rows))
        bank.append(feats(name)[keep])
        lengths.append(np.log(path_length(split.poses[split.traj_index[keep]], split.length[split.traj_index[keep]]) + 0.1))
    bank, lengths = torch.cat(bank).to(DEVICE).half(), torch.as_tensor(np.concatenate(lengths), device=DEVICE)
    query = feats(split_name)[episodes].to(DEVICE).half()
    out = []
    for s in range(0, len(query), 1024):
        top = (query[s:s + 1024] @ bank.T).float().topk(k, dim=1).indices
        out.append(lengths[top].mean(1))
    return torch.cat(out).cpu().numpy()


def trace(run, name, split_name, episodes, model, catalog, context):
    split = data.load(split_name)
    ti = split.traj_index[episodes]
    truth_np, truth_n_np = split.poses[ti], split.length[ti]
    truth, truth_n = torch.as_tensor(truth_np, device=DEVICE), torch.as_tensor(truth_n_np, device=DEVICE)
    samples, sample_n = predict.samples(run, split_name, 64, tta=True)
    samples, sample_n = samples[episodes], sample_n[episodes]
    chosen, chosen_n, best, calib = [], [], [], []
    for s in range(0, len(episodes), 512):
        p, c = samples[s:s + 512].to(DEVICE), sample_n[s:s + 512].to(DEVICE)
        a, b = decide.pick(p, c, 'smooth')
        chosen.append(a.cpu()); chosen_n.append(b.cpu())
        best.append(decide.against_truth(p, c, truth[s:s + 512], truth_n[s:s + 512]).max(1).values.cpu())
    chosen, chosen_n, best = torch.cat(chosen).double().numpy(), torch.cat(chosen_n).numpy(), 100 * torch.cat(best).numpy()
    score = metric.score_pairs(chosen, chosen_n, truth_np, truth_n_np)
    ans, _ = catalog.encode(truth, truth_n)
    rend, rend_n = catalog.render(ans, truth_n - 1)
    ceiling = 100 * metric.score_pairs(rend.double().cpu().numpy(), rend_n.cpu().numpy(), truth_np, truth_n_np)[:, 0]
    fixes = {a: 100 * metric.score_pairs(repaired(chosen, chosen_n, truth_np, truth_n_np, a), chosen_n, truth_np, truth_n_np)[:, 0]
             for a in ('length', 'direction', 'heading')}
    sample_len = np.stack([path_length(samples[:, j].numpy(), sample_n[:, j].numpy()) for j in range(samples.shape[1])], 1)
    true_len, chosen_len = path_length(truth_np, truth_n_np), path_length(chosen, chosen_n)
    pct = (sample_len < true_len[:, None]).mean(1)                       # truth's rank among the belief's lengths
    nll = head_nll(model, catalog, context, torch.as_tensor(episodes, device=DEVICE), truth, truth_n)
    knn = knn_length(split_name, episodes)
    sc = 100 * score[:, 0]
    worst = sc <= np.quantile(sc, 0.25)
    ratio = np.log((chosen_len + 0.1) / (true_len + 0.1))
    belief_med = np.log(np.median(sample_len, 1) + 0.1)
    log_true = np.log(true_len + 0.1)
    r2 = lambda pred: 1 - ((log_true - pred) ** 2).mean() / log_true.var()
    print(f'\n=== {name} ({len(episodes)} episodes): score {sc.mean():.2f}, lost {100 - sc.mean():.2f}')
    print(f'  where the lost points sit: renderer {100 - ceiling.mean():.2f} | truth outside the belief (ceiling - best sample) '
          f'{np.clip(ceiling - best, 0, None).mean():.2f} | belief breadth (best sample - submitted) {np.clip(best - sc, 0, None).mean():.2f}')
    print(f'  repair one aspect of the submitted path: length +{(fixes["length"] - sc).mean():.2f}, end direction +{(fixes["direction"] - sc).mean():.2f}, '
          f'heading +{(fixes["heading"] - sc).mean():.2f}')
    print(f'  distance: R2 of log length from belief median {r2(belief_med):.3f}, from submitted {r2(np.log(chosen_len + 0.1)):.3f}, '
          f'from input-space neighbours (analysis) {r2(knn):.3f}')
    print(f'  calibration: truth length percentile among samples: <10% {np.mean(pct < 0.1):.2f}  >90% {np.mean(pct > 0.9):.2f} (calibrated: 0.10 / 0.10)')
    print(f'  head NLL (stop, length, bend, facing): all {np.round(nll.mean(0), 3)}  worst quarter {np.round(nll[worst].mean(0), 3)}')
    for label, m in (('all', np.ones_like(worst)), ('worst quarter', worst)):
        print(f'  {label:13s} score {sc[m].mean():5.1f} | submitted too short (<0.8x) {np.mean(ratio[m] < np.log(0.8)):.2f}, too long (>1.25x) {np.mean(ratio[m] > np.log(1.25)):.2f} '
              f'| fix length +{(fixes["length"] - sc)[m].mean():.1f}, direction +{(fixes["direction"] - sc)[m].mean():.1f}, heading +{(fixes["heading"] - sc)[m].mean():.1f} '
              f'| true length {true_len[m].mean():.1f}, submitted {chosen_len[m].mean():.1f}')
    src = split.source[ti]
    for s in np.unique(src):
        m = src == s
        print(f'  {data.SOURCES[s]:10s} n={m.sum():5d} score {sc[m].mean():5.1f} lost-share {(100 - sc[m]).sum() / (100 - sc).sum():.2f} '
              f'| fix length +{(fixes["length"] - sc)[m].mean():.1f} direction +{(fixes["direction"] - sc)[m].mean():.1f} heading +{(fixes["heading"] - sc)[m].mean():.1f} '
              f'| R2 belief {1 - ((log_true[m] - belief_med[m]) ** 2).mean() / log_true[m].var():.2f} neighbours {1 - ((log_true[m] - knn[m]) ** 2).mean() / log_true[m].var():.2f}')
    style = split.style[episodes]
    end = lambda p, n: p[np.arange(len(p)), np.asarray(n) - 1, :2]
    np.savez(data.ROOT / 'runs' / run / f'trace_{split_name}.npz', episodes=episodes, score=sc, best=best, ceiling=ceiling,
             **{f'fix_{k}': v for k, v in fixes.items()}, true_len=true_len, chosen_len=chosen_len, pct=pct, nll=nll, knn=knn,
             true_end=end(metric_pad(truth_np, truth_n_np), truth_n_np), chosen_end=end(metric_pad(chosen, chosen_n), chosen_n))
    print('  by style: ' + ' | '.join(f'{n} {sc[style == i].mean():.1f}' for i, n in enumerate(('concise', 'intricate', 'landmark'))))
    return sc


def main():
    run = sys.argv[1]
    model, catalog, context_of = predict.load_run(run)
    seen = np.arange(len(data.load('val_seen')))
    unseen = data.load('val_unseen')
    tartan = np.flatnonzero(data.folds(unseen, 5)[unseen.traj_index] == 0)
    a = trace(run, 'in-domain (val_seen)', 'val_seen', seen, model, catalog, context_of('val_seen'))
    b = trace(run, 'TartanDrive fold 0', 'val_unseen', tartan, model, catalog, context_of('val_unseen'))
    print(f'\ntest estimate {0.555 * a.mean() + 0.445 * b.mean():.2f}; distance to 100: in-domain {0.555 * (100 - a.mean()):.1f}, TartanDrive {0.445 * (100 - b.mean()):.1f}')


if __name__ == '__main__':
    main()
