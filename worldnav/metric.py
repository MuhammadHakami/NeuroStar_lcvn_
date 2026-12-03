"""Exact WorldNav metric: a numba port of the official `demonstration.py`.

Everything is rigid-motion invariant, so callers work in the local frame of the
initial pose: start at (0, 0) with yaw 0.

    python -m worldnav.metric          # self-check against the official reference
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

EPS = 1e-12
TWO_PI = 2.0 * math.pi
GAUSS_X = np.array([
    -0.9894009349916499, -0.9445750230732326, -0.8656312023878318,
    -0.755404408355003, -0.6178762444026438, -0.45801677765722737,
    -0.2816035507792589, -0.09501250983763744, 0.09501250983763744,
    0.2816035507792589, 0.45801677765722737, 0.6178762444026438,
    0.755404408355003, 0.8656312023878318, 0.9445750230732326,
    0.9894009349916499])
GAUSS_W = np.array([
    0.027152459411753902, 0.062253523938647824, 0.09515851168249272,
    0.12462897125553399, 0.1495959888165767, 0.16915651939500265,
    0.1826034150449236, 0.1894506104550685, 0.1894506104550685,
    0.1826034150449236, 0.16915651939500265, 0.1495959888165767,
    0.12462897125553399, 0.09515851168249272, 0.062253523938647824,
    0.027152459411753902])


# ---------------------------------------------------------------- kinematics
@njit(cache=True)
def wrap(a):
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % TWO_PI - math.pi


@njit(cache=True)
def rollout(actions):
    """[[dx, dy, dyaw], ...] in the current local frame -> (xy [n+1, 2], yaw [n+1])."""
    n = actions.shape[0]
    xy = np.zeros((n + 1, 2))
    yaw = np.zeros(n + 1)
    for i in range(n):
        c, s = math.cos(yaw[i]), math.sin(yaw[i])
        xy[i + 1, 0] = xy[i, 0] + c * actions[i, 0] - s * actions[i, 1]
        xy[i + 1, 1] = xy[i, 1] + s * actions[i, 0] + c * actions[i, 1]
        yaw[i + 1] = yaw[i] + wrap(actions[i, 2])
    return xy, yaw


@njit(cache=True)
def to_actions(xy, yaw):
    """Inverse of `rollout` for poses given in any frame."""
    n = xy.shape[0] - 1
    out = np.zeros((n, 3))
    for i in range(n):
        c, s = math.cos(yaw[i]), math.sin(yaw[i])
        ex, ey = xy[i + 1, 0] - xy[i, 0], xy[i + 1, 1] - xy[i, 1]
        out[i, 0] = c * ex + s * ey
        out[i, 1] = -s * ex + c * ey
        out[i, 2] = wrap(yaw[i + 1] - yaw[i])
    return out


@njit(cache=True)
def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ------------------------------------------------------------ SR / ATE / RPE
@njit(cache=True)
def success(pred_xy, ref_xy):
    n = ref_xy.shape[0] - 1
    length = 0.0
    for i in range(n):
        length += _dist(ref_xy[i], ref_xy[i + 1])
    radius = max(length / n, 1.5)
    return 1.0 if _dist(pred_xy[-1], ref_xy[-1]) < radius else 0.0


@njit(cache=True)
def ate(pred_xy, ref_xy):
    count, last = ref_xy.shape[0] - 1, pred_xy.shape[0] - 1
    total = 0.0
    for j in range(1, count + 1):
        total += _dist(pred_xy[min(j, last)], ref_xy[j]) ** 2
    return math.sqrt(total / count)


@njit(cache=True)
def rpe(pred_xy, ref_xy):
    count, last = ref_xy.shape[0] - 1, pred_xy.shape[0] - 1
    total = 0.0
    for j in range(1, count + 1):
        now, before = pred_xy[min(j, last)], pred_xy[min(j - 1, last)]
        ex = (now[0] - before[0]) - (ref_xy[j, 0] - ref_xy[j - 1, 0])
        ey = (now[1] - before[1]) - (ref_xy[j, 1] - ref_xy[j - 1, 1])
        total += ex * ex + ey * ey
    return math.sqrt(total / count)


# -------------------------------------------------------- full-route fidelity
@njit(cache=True)
def _edge_free(point, a, b, radius):
    """Free interval of edge a->b within `radius` of point: (ok, lo, hi)."""
    vx, vy = b[0] - a[0], b[1] - a[1]
    wx, wy = a[0] - point[0], a[1] - point[1]
    aa = vx * vx + vy * vy
    cc = wx * wx + wy * wy - radius * radius
    if aa < 1e-24:
        return cc <= 1e-13, 0.0, 1.0
    bb = 2 * (wx * vx + wy * vy)
    disc = bb * bb - 4 * aa * cc
    if disc < -1e-13:
        return False, 0.0, 0.0
    root = math.sqrt(max(0.0, disc))
    lo = max(0.0, (-bb - root) / (2 * aa))
    hi = min(1.0, (-bb + root) / (2 * aa))
    return lo <= hi + 1e-12, lo, hi


@njit(cache=True)
def _outer_boundary(point, vertices, radius):
    n = vertices.shape[0] - 1
    ok, hi = np.zeros(n, np.bool_), np.zeros(n)
    end_reachable = True
    for k in range(n):
        f_ok, f_lo, f_hi = _edge_free(point, vertices[k], vertices[k + 1], radius)
        reach = end_reachable and f_ok and f_lo <= 1e-12
        ok[k], hi[k] = reach, f_hi
        end_reachable = reach and f_hi >= 1.0 - 1e-12
    return ok, hi


@njit(cache=True)
def _decide(pred, ref, radius):
    """Is the continuous Frechet distance of the two polylines <= radius?"""
    if _dist(pred[0], ref[0]) > radius + 1e-12 or _dist(pred[-1], ref[-1]) > radius + 1e-12:
        return False
    np_, nr = pred.shape[0], ref.shape[0]
    if np_ == 1:
        for r in range(nr):
            if _dist(pred[0], ref[r]) > radius + 1e-12:
                return False
        return True
    if nr == 1:
        for p in range(np_):
            if _dist(pred[p], ref[0]) > radius + 1e-12:
                return False
        return True
    left_ok, left_hi = _outer_boundary(pred[0], ref, radius)
    bot_ok, bot_hi = _outer_boundary(ref[0], pred, radius)
    prev_ok, prev_lo, prev_hi = np.zeros(nr - 1, np.bool_), np.zeros(nr - 1), np.zeros(nr - 1)
    last_top_ok, last_top_hi, last_right_ok, last_right_hi = False, 0.0, False, 0.0
    for i in range(np_ - 1):
        cur_ok, cur_lo, cur_hi = np.zeros(nr - 1, np.bool_), np.zeros(nr - 1), np.zeros(nr - 1)
        top_ok, top_lo, top_hi = False, 0.0, 0.0
        for j in range(nr - 1):
            if i == 0:
                l_ok, l_lo = left_ok[j], 0.0
            else:
                l_ok, l_lo = prev_ok[j], prev_lo[j]
            if j == 0:
                b_ok, b_lo = bot_ok[i], 0.0
            else:
                b_ok, b_lo = top_ok, top_lo
            rf_ok, rf_lo, rf_hi = _edge_free(pred[i + 1], ref[j], ref[j + 1], radius)
            tf_ok, tf_lo, tf_hi = _edge_free(ref[j + 1], pred[i], pred[i + 1], radius)
            if b_ok:
                r_ok, r_lo, r_hi = rf_ok, rf_lo, rf_hi
            elif l_ok and rf_ok:
                r_lo, r_hi = max(rf_lo, l_lo), rf_hi
                r_ok = r_lo <= r_hi + 1e-12
            else:
                r_ok, r_lo, r_hi = False, 0.0, 0.0
            if l_ok:
                t_ok, t_lo, t_hi = tf_ok, tf_lo, tf_hi
            elif b_ok and tf_ok:
                t_lo, t_hi = max(tf_lo, b_lo), tf_hi
                t_ok = t_lo <= t_hi + 1e-12
            else:
                t_ok, t_lo, t_hi = False, 0.0, 0.0
            cur_ok[j], cur_lo[j], cur_hi[j] = r_ok, r_lo, r_hi
            top_ok, top_lo, top_hi = t_ok, t_lo, t_hi
            if i == np_ - 2 and j == nr - 2:
                last_top_ok, last_top_hi, last_right_ok, last_right_hi = t_ok, t_hi, r_ok, r_hi
        prev_ok, prev_lo, prev_hi = cur_ok, cur_lo, cur_hi
    return (last_top_ok and last_top_hi >= 1.0 - 1e-12) or (last_right_ok and last_right_hi >= 1.0 - 1e-12)


@njit(cache=True)
def _canonical(points):
    out = np.empty_like(points)
    n = 0
    for k in range(points.shape[0]):
        if n == 0 or _dist(points[k], out[n - 1]) > 1e-12:
            out[n] = points[k]
            n += 1
    return out[:n].copy()


@njit(cache=True)
def frechet(pred, ref, relative_precision=1e-9):
    """Upper bracket of the continuous Frechet distance (official scaling and precision)."""
    scale = 0.0
    for k in range(pred.shape[0]):
        scale = max(scale, _dist(pred[k], ref[0]))
    for k in range(ref.shape[0]):
        scale = max(scale, _dist(ref[k], ref[0]))
    if scale == 0.0:
        return 0.0
    p = _canonical((pred - ref[0]) / scale)
    r = _canonical((ref - ref[0]) / scale)
    if p.shape[0] == r.shape[0] and np.all(p == r):
        return 0.0
    lo = max(_dist(p[0], r[0]), _dist(p[-1], r[-1]))
    hi = 0.0
    for a in range(p.shape[0]):
        for b in range(r.shape[0]):
            hi = max(hi, _dist(p[a], r[b]))
    while hi - lo > relative_precision:
        middle = (lo + hi) / 2.0
        if _decide(p, r, middle):
            hi = middle
        else:
            lo = middle
    return scale * hi


@njit(cache=True)
def _path_length(xy):
    total = 0.0
    for k in range(xy.shape[0] - 1):
        total += _dist(xy[k], xy[k + 1])
    return total


@njit(cache=True)
def full_route_fidelity(pred_xy, ref_xy):
    span = 0.0
    for k in range(ref_xy.shape[0]):
        span = max(span, _dist(ref_xy[k], ref_xy[0]))
    xmin, xmax = ref_xy[:, 0].min(), ref_xy[:, 0].max()
    ymin, ymax = ref_xy[:, 1].min(), ref_xy[:, 1].max()
    lower = 0.0
    for k in range(pred_xy.shape[0]):
        x, y = pred_xy[k, 0], pred_xy[k, 1]
        lower = max(lower, math.hypot(max(xmin - x, 0.0, x - xmax), max(ymin - y, 0.0, y - ymax)))
    if span > 1e-12 and lower >= span:
        fidelity = 0.0
    else:
        upper = frechet(pred_xy, ref_xy)
        fidelity = max(0.0, 1.0 - upper / span) if span > 1e-12 else math.exp(-upper / 0.025)
    pred_length = _path_length(pred_xy)
    if pred_length > 1e-12:
        fidelity *= min(1.0, _path_length(ref_xy) / pred_length)
    return fidelity


# --------------------------------------------------- heading & turn fidelity
@njit(cache=True)
def _canonical_yaws(yaws):
    out = np.empty(yaws.shape[0])
    out[0] = yaws[0]
    for k in range(1, yaws.shape[0]):
        d = math.atan2(math.sin(yaws[k] - yaws[k - 1]), math.cos(yaws[k] - yaws[k - 1]))
        if abs(d) <= 1e-12:
            d = 0.0
        if abs(abs(d) - math.pi) <= 1e-10:
            d = math.pi
        out[k] = out[k - 1] + d
    return out


@njit(cache=True)
def _move_pieces(xy, yaw):
    """Rows (s0, s1, yaw0, yaw1) for each moving step, plus the travelled length."""
    out = np.empty((xy.shape[0] - 1, 4))
    n, length = 0, 0.0
    for i in range(xy.shape[0] - 1):
        amount = _dist(xy[i], xy[i + 1])
        if amount > EPS:
            out[n, 0], out[n, 1], out[n, 2], out[n, 3] = length, length + amount, yaw[i], yaw[i + 1]
            length += amount
            n += 1
    return out[:n], length


@njit(cache=True)
def _yaw_at(pieces, last_yaw, s):
    n = pieces.shape[0]
    if n == 0 or s >= pieces[n - 1, 1]:
        return last_yaw
    j = np.searchsorted(pieces[:, 1], s, side='right')
    if j >= n:
        return last_yaw
    a, b, y0, y1 = pieces[j, 0], pieces[j, 1], pieces[j, 2], pieces[j, 3]
    return y0 + (y1 - y0) * (s - a) / (b - a)


@njit(cache=True)
def _cuts(first, second, end):
    out = np.empty(2 + 2 * (first.shape[0] + second.shape[0]))
    out[0], out[1] = 0.0, end
    n = 2
    for pieces in (first, second):
        for k in range(pieces.shape[0]):
            out[n], out[n + 1] = pieces[k, 0], pieces[k, 1]
            n += 2
    out.sort()
    return out


@njit(cache=True)
def _move_error(px, py, rx, ry):
    pp, lp = _move_pieces(px, py)
    rr, lr = _move_pieces(rx, ry)
    if lr <= EPS:
        return (1.0 - math.cos(py[-1] - ry[-1])) / 2.0
    cuts = _cuts(pp, rr, max(lp, lr))
    integral = 0.0
    for k in range(cuts.shape[0] - 1):
        a, b = cuts[k], cuts[k + 1]
        if b - a <= EPS:
            continue
        gap_a = _yaw_at(pp, py[-1], a + EPS * (b - a)) - _yaw_at(rr, ry[-1], a + EPS * (b - a))
        gap_b = _yaw_at(pp, py[-1], b - EPS * (b - a)) - _yaw_at(rr, ry[-1], b - EPS * (b - a))
        rate = (gap_b - gap_a) / (b - a)
        if abs(rate) < 1e-10:
            integral += (b - a) * (1.0 - math.cos((gap_a + gap_b) / 2.0)) / 2.0
        else:
            integral += (b - a) / 2.0 - (math.sin(gap_b) - math.sin(gap_a)) / (2.0 * rate)
    return integral / lr


@njit(cache=True)
def _turn_pieces(xy, yaw):
    """Rows (t0, t1, x0, y0, x1, y1, yaw0, yaw1, sign) for each turning step, plus total turn."""
    out = np.empty((yaw.shape[0] - 1, 9))
    n, total = 0, 0.0
    for i in range(yaw.shape[0] - 1):
        change = yaw[i + 1] - yaw[i]
        size = abs(change)
        if size <= EPS:
            continue
        out[n, 0], out[n, 1] = total, total + size
        out[n, 2], out[n, 3], out[n, 4], out[n, 5] = xy[i, 0], xy[i, 1], xy[i + 1, 0], xy[i + 1, 1]
        out[n, 6], out[n, 7], out[n, 8] = yaw[i], yaw[i + 1], 1.0 if change > 0 else -1.0
        total += size
        n += 1
    return out[:n], total


@njit(cache=True)
def _turn_cost(px, py, rx, ry, spatial_scale):
    pp, tp = _turn_pieces(px, py)
    rr, tr = _turn_pieces(rx, ry)
    if max(tp, tr) <= EPS:
        return 0.0
    cuts = _cuts(pp, rr, max(tp, tr))
    integral = 0.0
    for k in range(cuts.shape[0] - 1):
        a, b = cuts[k], cuts[k + 1]
        if b - a <= EPS:
            continue
        mid = (a + b) / 2.0
        ip = np.searchsorted(pp[:, 1], mid, side='right')
        ir = np.searchsorted(rr[:, 1], mid, side='right')
        if ip >= pp.shape[0] or ir >= rr.shape[0] or pp[ip, 8] != rr[ir, 8]:
            integral += b - a
            continue
        half = (b - a) / 2.0
        p, r = pp[ip], rr[ir]
        for g in range(16):
            at = mid + half * GAUSS_X[g]
            fp = (at - p[0]) / (p[1] - p[0])
            fr = (at - r[0]) / (r[1] - r[0])
            ex = (p[2] + (p[4] - p[2]) * fp) - (r[2] + (r[4] - r[2]) * fr)
            ey = (p[3] + (p[5] - p[3]) * fp) - (r[3] + (r[5] - r[3]) * fr)
            yaw_gap = (p[6] + (p[7] - p[6]) * fp) - (r[6] + (r[7] - r[6]) * fr)
            agree = math.exp(-(ex * ex + ey * ey) / (spatial_scale * spatial_scale)) * (1.0 + math.cos(yaw_gap)) / 2.0
            integral += half * GAUSS_W[g] * (1.0 - agree)
    return integral / TWO_PI


@njit(cache=True)
def heading_turn_fidelity(pred_xy, pred_yaw, ref_xy, ref_yaw):
    ref_yaw = _canonical_yaws(ref_yaw)
    span = 0.0
    for k in range(ref_xy.shape[0]):
        span = max(span, _dist(ref_xy[k], ref_xy[0]))
    movement_error = _move_error(pred_xy, pred_yaw, ref_xy, ref_yaw)
    turn_cost = _turn_cost(pred_xy, pred_yaw, ref_xy, ref_yaw, span if span > 1e-12 else 1.0)
    return min(1.0, max(0.0, 1.0 - movement_error) / (1.0 + turn_cost))


# ------------------------------------------------------------ composite score
@njit(cache=True)
def episode(pred_xy, pred_yaw, ref_xy, ref_yaw):
    """-> [score in 0..1, SR, ATE, RPE, full-route fidelity, heading-turn fidelity]."""
    route = full_route_fidelity(pred_xy, ref_xy)
    head = heading_turn_fidelity(pred_xy, pred_yaw, ref_xy, ref_yaw)
    sr, a, r = success(pred_xy, ref_xy), ate(pred_xy, ref_xy), rpe(pred_xy, ref_xy)
    score = route * (1.0 + head) / 2.0 * (0.70 + 0.10 * sr + 0.10 / (1.0 + a) + 0.10 / (1.0 + r))
    return np.array([score, sr, a, r, route, head])


@njit(parallel=True, cache=True)
def score_pairs(pred, pred_len, ref, ref_len):
    """Score episode i of `pred` against episode i of `ref`.

    pred, ref: [N, T, 3] padded local-frame poses (x, y, yaw); *_len: number of valid poses.
    """
    out = np.zeros((pred.shape[0], 6))
    for i in prange(pred.shape[0]):
        p, r = pred[i, :pred_len[i]], ref[i, :ref_len[i]]
        out[i] = episode(p[:, :2].copy(), p[:, 2].copy(), r[:, :2].copy(), r[:, 2].copy())
    return out


COLUMNS = ('score', 'sr', 'ate', 'rpe', 'route', 'heading')


def summarize(rows):
    """Mean of each column as the leaderboard shows it (score on a 0-100 scale)."""
    mean = np.asarray(rows).mean(0)
    return {name: float(value) * (100.0 if name == 'score' else 1.0) for name, value in zip(COLUMNS, mean)}


def _self_check(trials=400, seed=0):
    """Compare against the official reference on random walks and near-copies."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        'demonstration', Path(__file__).resolve().parents[1] / 'external/worldnav-challenge/demonstration.py')
    ref_impl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref_impl)
    rng = np.random.default_rng(seed)

    def walk(n):
        acts = np.stack([rng.gamma(2.0, 0.15, n), rng.normal(0, 0.03, n), rng.normal(0, 0.25, n)], 1)
        acts[rng.random(n) < 0.15, :2] = 0.0   # turns in place
        acts[rng.random(n) < 0.15, 2] = 0.0    # straight steps
        return acts

    worst = 0.0
    for trial in range(trials):
        ref_actions = walk(int(rng.integers(7, 35)))
        mode = trial % 4
        if mode == 0:
            pred_actions = walk(int(rng.integers(1, 64)))
        elif mode == 1:
            pred_actions = ref_actions + rng.normal(0, 0.05, ref_actions.shape)
        elif mode == 2:
            pred_actions = ref_actions[: int(rng.integers(1, len(ref_actions) + 1))]
        else:
            pred_actions = np.concatenate([ref_actions, walk(int(rng.integers(1, 8)))])
        (pxy, pyaw), (rxy, ryaw) = rollout(pred_actions), rollout(ref_actions)
        ryaw = np.array([wrap(y) for y in ryaw])   # recorded yaws are wrapped
        mine = episode(pxy, pyaw, rxy, ryaw)
        P, R = [tuple(p) for p in pxy], [tuple(r) for r in rxy]
        step = math.fsum(math.dist(a, b) for a, b in zip(R, R[1:])) / (len(R) - 1)
        theirs = [None, ref_impl.success_rate(P, R[-1], step), ref_impl.absolute_trajectory_error(P, R),
                  ref_impl.relative_pose_error(P, R), ref_impl.full_route_fidelity(P, R),
                  ref_impl.heading_and_turn_fidelity(P, list(pyaw), R, list(ryaw))]
        theirs[0] = theirs[4] * (1 + theirs[5]) / 2 * (0.7 + 0.1 * theirs[1] + 0.1 / (1 + theirs[2]) + 0.1 / (1 + theirs[3]))
        worst = max(worst, float(np.abs(mine - np.array(theirs)).max()))
        assert worst < 1e-7, (trial, mine, theirs)
    exact = episode(rxy, rollout(ref_actions)[1], rxy, ryaw)
    assert abs(exact[0] - 1.0) < 1e-9, exact
    print(f'metric port matches the official reference on {trials} pairs (max abs diff {worst:.1e})')


if __name__ == '__main__':
    _self_check()


@njit(parallel=True, cache=True)
def score_matrix(pred, pred_len, ref, ref_len):
    """Composite score (0..1) of every candidate against every reference: [N_ref, K_pred] float32."""
    out = np.zeros((ref.shape[0], pred.shape[0]), np.float32)
    for n in prange(ref.shape[0]):
        r = ref[n, :ref_len[n]]
        rxy, ryaw = r[:, :2].copy(), r[:, 2].copy()
        for k in range(pred.shape[0]):
            p = pred[k, :pred_len[k]]
            out[n, k] = episode(p[:, :2].copy(), p[:, 2].copy(), rxy, ryaw)[0]
    return out
