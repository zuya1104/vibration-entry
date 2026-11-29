#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input) with
keys "timestamps" and "values", and writes one JSON line per matching .out
file in MAKEFUN_OUTPUT_DIR (default /output) with keys "label" and
"onset_time". Python 3.13 standard library only; deterministic, no network.

Method:
  1. Drop inactive "floor" readings: values far below the series' dominant
     level (densest log-window). Floor readings sit ~1-10% of the active
     baseline, while a genuine low operating level stays within ~4x of the
     high level.
  2. Rules A / B for insufficient_data on the active set (glitches count).
  3. Drop isolated glitches (a reading >2.5x from the median on both sides)
     for shape analysis only.
  4. Scan for the first reading that departs from its earlier level: the
     reading itself must clear the earlier high level and the readings after
     it must stay elevated. Each candidate is tested for a spike (elevated
     block, then recovery) and for a step (an abrupt move to a persistent
     higher plateau). A sustained rise is found separately with a continuous
     two-piece linear fit (flat, then climbing) on binned log-values, so a
     slow pre-rise drift cannot be mistaken for the rise itself.
     Every structural test is confirmed on the raw readings at both the low
     and the high quantile, so a mere shift in the mix of recurring
     operating levels cannot mimic a change.
  5. Enforce the confirmation requirements and rule C (a tail departure
     with too few readings is insufficient_data, a decaying tail is a
     restart transient and means no_change).
"""

import bisect
import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")

LOG5 = math.log(5.0)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile(xs, q):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    f = pos - lo
    return s[lo] * (1.0 - f) + s[hi] * f


def low_high(vals):
    """(low, high) operating levels of a set of values.

    Split the log-values at their largest gap (a factor of 2 or more);
    the low level is the median below the gap, the high level the median
    above it. With no such gap the set has one level and both are its
    median. Using cluster medians instead of tail quantiles keeps the
    levels stable when the mix of two operating levels varies.
    """
    if not vals:
        return 0.0, 0.0
    logs = sorted(math.log10(v) for v in vals if v > 0)
    if not logs:
        return 0.0, 0.0
    best_gap = 0.0
    best_j = -1
    for j in range(len(logs) - 1):
        g = logs[j + 1] - logs[j]
        if g > best_gap:
            best_gap = g
            best_j = j
    if best_gap >= 0.3 and best_j >= 2 and len(logs) - best_j - 1 >= 2:
        low = 10.0 ** median(logs[:best_j + 1])
        high = 10.0 ** median(logs[best_j + 1:])
        return low, high
    med = 10.0 ** median(logs)
    return med, med


def sample_idx(n, cap):
    if n <= cap:
        return list(range(n))
    step = n / cap
    return [int(i * step) for i in range(cap)]


# ---------------------------------------------------------------- floor ----

def dominant_level(vals):
    """Level of the densest 0.3-wide window in log10 (a factor of 2)."""
    logs = sorted(math.log10(v) for v in vals if v > 0)
    if not logs:
        return 0.0
    best_j = 0
    best_c = 0
    j = 0
    for i in range(len(logs)):
        while logs[i] - logs[j] > 0.3:
            j += 1
        c = i - j + 1
        if c > best_c:
            best_c = c
            best_j = j
    return 10.0 ** median(logs[best_j:best_j + best_c])


def split_floor(ts, vs):
    """Return (active indices, floor threshold)."""
    dom = dominant_level(vs)
    thr = dom / 6.5 if dom > 0 else 0.0
    act = [i for i, v in enumerate(vs) if v >= thr]
    return act, thr


# -------------------------------------------------------------- glitches ----

def remove_glitches(ts, vs):
    """Indices to keep: drop only egregious isolated spikes.

    A reading counts as a glitch only when it stands >5x away from BOTH
    its immediate neighbours in the same direction. Window medians are not
    used: with recurring operating levels several times apart, a window
    median lands on one level or the other and would eat a whole level.
    """
    n = len(vs)
    if n < 3:
        return list(range(n))
    lg = [math.log(v) for v in vs]
    keep = [True] * n
    for i in range(n):
        if i == 0 or i == n - 1:
            continue
        dl = lg[i] - lg[i - 1]
        dr = lg[i] - lg[i + 1]
        if dl > LOG5 and dr > LOG5:
            keep[i] = False
        elif -dl > LOG5 and -dr > LOG5:
            keep[i] = False
    return [i for i, k in enumerate(keep) if k]


# ------------------------------------------------------------------ bins ----

def make_bins(ts, lg, span):
    """Aggregate log-values into time bins; return (bt, by, bw, width)."""
    if span <= 0:
        span = 1.0
    w = span / 120.0
    if w < 0.5:
        w = 0.5
    elif w > 5.0:
        w = 5.0
    nb = int(span / w) + 1
    if nb > 300:
        nb = 300
        w = span / nb
    t0 = ts[0]
    sums = {}
    cnts = {}
    for t, y in zip(ts, lg):
        b = int((t - t0) / w)
        if b >= nb:
            b = nb - 1
        sums[b] = sums.get(b, 0.0) + y
        cnts[b] = cnts.get(b, 0) + 1
    bt, by, bw = [], [], []
    for b in sorted(sums):
        bt.append(t0 + (b + 0.5) * w)
        by.append(sums[b] / cnts[b])
        bw.append(float(cnts[b]))
    return bt, by, bw, w


class Prefix:
    """Weighted prefix sums for O(1) segment fit costs on the bins."""

    def __init__(self, bt, by, bw):
        n = len(bt)
        self.W = [0.0] * (n + 1)
        self.WY = [0.0] * (n + 1)
        self.WY2 = [0.0] * (n + 1)
        self.WT = [0.0] * (n + 1)
        self.WTT = [0.0] * (n + 1)
        self.WTY = [0.0] * (n + 1)
        for i in range(n):
            w = bw[i]
            y = by[i]
            t = bt[i]
            self.W[i + 1] = self.W[i] + w
            self.WY[i + 1] = self.WY[i] + w * y
            self.WY2[i + 1] = self.WY2[i] + w * y * y
            self.WT[i + 1] = self.WT[i] + w * t
            self.WTT[i + 1] = self.WTT[i] + w * t * t
            self.WTY[i + 1] = self.WTY[i] + w * t * y

    def seg(self, a, b):
        return (self.W[b] - self.W[a], self.WY[b] - self.WY[a],
                self.WY2[b] - self.WY2[a], self.WT[b] - self.WT[a],
                self.WTT[b] - self.WTT[a], self.WTY[b] - self.WTY[a])

    def const_cost(self, a, b):
        w, wy, wy2, _, _, _ = self.seg(a, b)
        if w <= 0:
            return 0.0
        c = wy2 - wy * wy / w
        return c if c > 0.0 else 0.0

    def const_mean(self, a, b):
        w, wy, _, _, _, _ = self.seg(a, b)
        return wy / w if w > 0 else 0.0


def hinge_fit(P, B, k, tk):
    """Continuous two-piece linear fit joined at tk; returns (cost, a, b1, b2).

    y = a + b1*min(t-tk, 0) + b2*max(t-tk, 0); bins [0, k) are the pre part,
    bins [k, B) the post part.
    """
    w1, wy1, wy21, wt1, wtt1, wty1 = P.seg(0, k)
    w2, wy2, wy22, wt2, wtt2, wty2 = P.seg(k, B)
    sw = w1 + w2
    sy = wy1 + wy2
    syy = wy21 + wy22
    s1 = wt1 - tk * w1
    q1 = wtt1 - 2.0 * tk * wt1 + tk * tk * w1
    sy1 = wty1 - tk * wy1
    s2 = wt2 - tk * w2
    q2 = wtt2 - 2.0 * tk * wt2 + tk * tk * w2
    sy2 = wty2 - tk * wy2
    eps = 1e-12
    a = b1 = b2 = 0.0
    if q1 > eps and q2 > eps:
        den = sw - s1 * s1 / q1 - s2 * s2 / q2
        if den <= eps:
            a = sy / sw if sw > 0 else 0.0
        else:
            a = (sy - s1 * sy1 / q1 - s2 * sy2 / q2) / den
            b1 = (sy1 - s1 * a) / q1
            b2 = (sy2 - s2 * a) / q2
    elif q1 > eps:
        b2 = 0.0
        den = sw - s1 * s1 / q1
        if den <= eps:
            a = sy / sw if sw > 0 else 0.0
        else:
            a = (sy - s1 * sy1 / q1) / den
            b1 = (sy1 - s1 * a) / q1
    elif q2 > eps:
        b1 = 0.0
        den = sw - s2 * s2 / q2
        if den <= eps:
            a = sy / sw if sw > 0 else 0.0
        else:
            a = (sy - s2 * sy2 / q2) / den
            b2 = (sy2 - s2 * a) / q2
    else:
        a = sy / sw if sw > 0 else 0.0
    cost = syy - (a * sy + b1 * sy1 + b2 * sy2)
    return (cost if cost > 0.0 else 0.0), a, b1, b2


# -------------------------------------------------------------- classify ----

def first_elevated(ts, vs, t_lo, t_hi, thr):
    """First reading in [t_lo, t_hi] above thr whose next-3 median is too.

    The next readings are the three AFTER the candidate: including the
    candidate itself in the median lets a single borderline reading at the
    top of the normal range claim an onset.
    """
    n = len(ts)
    for i in range(n):
        if ts[i] < t_lo:
            continue
        if ts[i] > t_hi:
            break
        if vs[i] > thr:
            nxt = vs[i + 1:min(n, i + 4)]
            if len(nxt) >= 2 and median(nxt) > thr:
                return ts[i]
    return None


def spike_from(ct, cv, i0, pre_med, pre_low, pre_high):
    """Onset of a spike starting near i0, or None.

    An elevated block (readings >= 1.25x the earlier high level) that lasts
    at least 5 readings and 2 days, stays elevated through its tail, and is
    followed by a recovery to near the earlier high level. Five readings
    is the floor: sparser sampling can leave a short spike with only
    five elevated readings, and five in a row at 1.25x is not noise.
    """
    m = len(ct)
    thr = pre_high * 1.25
    j = i0
    skipped = 0
    while j < m and cv[j] < thr and skipped < 10 and ct[j] - ct[i0] <= 7.0:
        j += 1
        skipped += 1
    if j >= m or cv[j] < thr:
        return None
    s = j
    below = 0
    end = None
    last_high = ct[s]
    while j < m and ct[j] - last_high <= 45.0 and ct[j] - ct[s] <= 365.0:
        if cv[j] < thr:
            below += 1
            if below >= 4:
                end = j - 3
                break
        else:
            below = 0
            last_high = ct[j]
        j += 1
    if end is None:
        return None
    block = cv[s:end]
    if len(block) < 5:
        return None
    if ct[end - 1] - ct[s] < 2.0:
        return None
    rec = cv[end:end + 400]
    if len(rec) < 4:
        return None
    _rec_low, rec_high = low_high(rec)
    if not (0.8 * pre_high <= rec_high <= 1.4 * pre_high):
        return None
    _blk_low, blk_high = low_high(block)
    blk_med = median(block)
    tail = sorted(block)[len(block) * 2 // 3:]
    if blk_high < pre_high * 1.3 or blk_med < pre_med * 1.3:
        return None
    if median(tail) < pre_med * 1.25:
        return None
    return ct[s]


def step_from(ct, cv, i, pre_vals, pre_med, pre_q80, pre_low, pre_high):
    """Onset of a step starting near candidate i, or None.

    The post level must stay elevated through the end in every time window,
    at the median and at BOTH operating levels alike, so a mere shift in
    the mix of recurring levels cannot pass as a step.
    """
    m = len(ct)
    # The onset must clear the earlier HIGH level by 15%: the top of a
    # two-level baseline's normal range sits well above its q80, so a
    # threshold just above q80 lets ordinary high-level readings claim
    # an onset a day early.
    thr_gen = max(pre_med * 1.15, pre_high * 1.15)
    on0 = first_elevated(ct, cv, ct[i] - 7.0, ct[i] + 7.0, thr_gen)
    t0 = ct[i] if on0 is None else on0
    i0 = bisect.bisect_left(ct, t0)
    post_s = sample_idx(m - i0, 400)
    post_t = [ct[i0 + k] for k in post_s]
    post_v = [cv[i0 + k] for k in post_s]
    if len(post_v) < 7:
        return None
    if median(post_v) < pre_med * 1.18:
        return None
    t_start = ct[i0]
    t_end = ct[-1]
    span = t_end - t_start
    if span <= 0:
        return None
    highs = []
    for w in range(3):
        wlo = t_start + span * w / 3.0
        whi = t_start + span * (w + 1) / 3.0
        wv = [v for t, v in zip(post_t, post_v)
              if wlo <= t < whi or (w == 2 and t == t_end)]
        if len(wv) < 2:
            continue
        w_low, w_high = low_high(wv)
        highs.append(w_high)
        if (median(wv) < pre_med * 1.15
                or w_high < pre_high * 1.12
                or w_low < pre_low * 1.12):
            return None
    # A step's plateau is stable end to end; a spike's block is well above
    # its recovery, so the window high levels must agree with each other.
    if len(highs) >= 2 and max(highs) > 1.35 * min(highs):
        return None
    return t0


def _hinge_onset(bt, by, bw, ct, cv):
    """Onset of a sustained rise in these bins, or (None, info).

    Fits a continuous two-piece line to the binned log-values and takes
    the latest join within 15% of the best cost (the cost curve is nearly
    flat for joins before the true onset, since the pre line absorbs a
    slow drift). `info` is (b1, b2, improvement) for the best join, so
    the caller can tell a rise that flattens off from a step.
    """
    B = len(bt)
    if B < 6:
        return None, None
    P = Prefix(bt, by, bw)
    cost0 = P.const_cost(0, B)
    if cost0 <= 1e-12:
        return None, None
    best = None
    best_cost = None
    for k in range(2, B - 1):
        tk = 0.5 * (bt[k - 1] + bt[k])
        c, a, b1, b2 = hinge_fit(P, B, k, tk)
        if best_cost is None or c < best_cost:
            best_cost = c
            best = (c, k, tk, a, b1, b2)
    if best is None:
        return None, None
    info = (best[4], best[5], (cost0 - best_cost) / cost0)
    # The join must leave a confirmable post segment behind it, and its
    # pre segment must be (nearly) flat: the cost curve stays flat for
    # joins anywhere inside a linear climb, so without this the latest
    # join lands deep inside the rise, where the pre line itself has
    # already climbed most of the way.
    late = None
    for k in range(2, B - 1):
        tk = 0.5 * (bt[k - 1] + bt[k])
        c, a, b1, b2 = hinge_fit(P, B, k, tk)
        if c <= best_cost * 1.15:
            pre_ratio = 10.0 ** (b1 * (tk - bt[0])) if b1 > 0 else 1.0
            if pre_ratio > 1.8:
                continue
            n_post = len(ct) - bisect.bisect_left(ct, tk)
            if bt[-1] - tk >= 14.0 and n_post >= 7:
                late = (c, k, tk, a, b1, b2)
    if late is not None:
        best = late
    c, k, tk, a, b1, b2 = best
    if (cost0 - c) / cost0 < 0.25:
        return None, info
    if b2 <= 0:
        return None, info
    post_ratio = 10.0 ** (b2 * (bt[-1] - tk))
    if post_ratio < 1.35:
        return None, info
    pre_ratio = 10.0 ** (b1 * (tk - bt[0])) if b1 > 0 else 1.0
    if pre_ratio > 1.8:
        return None, info
    # The post line must actually fit the post segment (a step is a jump,
    # not a climb: its post line fits worse than the post mean).
    ss_tot = 0.0
    ss_res = 0.0
    pm = P.const_mean(k, B)
    for j in range(k, B):
        r = by[j] - pm
        ss_tot += bw[j] * r * r
        r2 = by[j] - (a + b2 * (bt[j] - tk))
        ss_res += bw[j] * r2 * r2
    if ss_tot <= 1e-12 or 1.0 - ss_res / ss_tot < 0.5:
        return None, info
    pre = [v for t, v in zip(ct, cv) if t < tk]
    post = [v for t, v in zip(ct, cv) if t >= tk]
    late = post[len(post) * 2 // 3:]
    if len(pre) < 6 or len(late) < 3:
        return None, info
    if (quantile(late, 0.1) < quantile(pre, 0.1) * 1.15
            or quantile(late, 0.9) < quantile(pre, 0.9) * 1.15):
        return None, info
    # The join itself is the onset: the bin grid already locates it to
    # about a day, and refining it against single readings only chases
    # pre-rise drift noise.
    return tk, info


def rise_from(ct, cv):
    """Onset of a sustained rise from the continuous hinge fit, or None.

    A rise that later flattens into a plateau puts the hinge's join at
    the flattening point, with a flat post line and a rising pre line:
    the climb then lives in the pre segment, so the fit is re-run on
    that segment alone to find where the climb actually starts.
    """
    m = len(ct)
    if m < 15:
        return None
    clg = [math.log10(v) for v in cv]
    span = ct[-1] - ct[0]
    bt, by, bw, _binw = make_bins(ct, clg, span)
    on, info = _hinge_onset(bt, by, bw, ct, cv)
    if on is not None:
        return on
    if info is None:
        return None
    b1, b2, improvement = info
    if b2 > 0.002 or b1 <= 0.002 or improvement < 0.25:
        return None
    # Find the join index of the best fit again to bound the pre segment.
    B = len(bt)
    P = Prefix(bt, by, bw)
    best_k = None
    best_cost = None
    for k in range(2, B - 1):
        tk = 0.5 * (bt[k - 1] + bt[k])
        c, _a, _b1, _b2 = hinge_fit(P, B, k, tk)
        if best_cost is None or c < best_cost:
            best_cost = c
            best_k = k
    if best_k is None or best_k < 6:
        return None
    on2, _info2 = _hinge_onset(bt[:best_k], by[:best_k], bw[:best_k],
                                ct, cv)
    return on2


def rule_c_tail(at, ct, cv):
    """Rule C: a clear upward departure only at the very end, with 2-5
    elevated readings and too little time to confirm it, is
    insufficient_data rather than no_change. A decaying tail (restart
    transient), a return to an earlier high regime, or a lone glitch
    does not trigger it. Times come from the full active set, before
    glitch removal; the elevation test uses the cleaned series.
    """
    m = len(ct)
    if m < 15 or len(at) < 15:
        return False
    ref = median(cv[:-5])
    if ref <= 0:
        return False
    j = m - 1
    while j >= 0 and cv[j] >= ref * 1.25:
        j -= 1
    n_tail = m - 1 - j
    if n_tail < 2 or n_tail > 5:
        return False
    tail = cv[j + 1:]
    first_tail_t = ct[j + 1]
    ia = bisect.bisect_left(at, first_tail_t)
    last_pre_t = at[ia - 1] if ia > 0 else at[0]
    if at[-1] - 0.5 * (last_pre_t + first_tail_t) >= 7.0:
        return False
    # Decaying tail: a restart transient, not a departure.
    if len(tail) >= 2 and median(tail[-2:]) < 0.7 * median(tail[:2]):
        return False
    # Return to an earlier high regime: not a departure.
    pre_q90 = quantile([v for t, v in zip(ct, cv) if t < first_tail_t],
                       0.9)
    if pre_q90 > 0 and 0.8 * pre_q90 <= median(tail) <= 1.25 * pre_q90:
        return False
    return True


def classify(ts, vs):
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    act_idx, _thr = split_floor(ts, vs)
    at = [ts[i] for i in act_idx]
    av = [vs[i] for i in act_idx]
    na = len(at)
    # Rule A: fewer than 15 active readings.
    if na < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days (glitches kept as timestamps).
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    keep = remove_glitches(at, av)
    ct = [at[i] for i in keep]
    cv = [av[i] for i in keep]
    if len(ct) < 15:
        ct, cv = at, av
    m = len(ct)

    # Collect departure candidates: a reading that clears the earlier high
    # level (read from [t-35, t-3], so a gradual rise cannot hide inside
    # its own trailing window) whose following readings stay elevated.
    cands = []
    scan = list(range(m)) if m <= 2000 else sample_idx(m, 2000)
    for i in scan:
        ti = ct[i]
        lo = bisect.bisect_left(ct, ti - 35.0)
        hi = bisect.bisect_left(ct, ti - 3.0)
        pre_idx = list(range(lo, hi))
        if len(pre_idx) < 6:
            pre_idx = list(range(max(0, i - 12), i))
        if len(pre_idx) < 6:
            continue
        if ct[pre_idx[-1]] - ct[pre_idx[0]] < 8.0:
            continue
        pre_s = sample_idx(len(pre_idx), 200)
        pre_vals = [cv[pre_idx[k]] for k in pre_s]
        pre_med = median(pre_vals)
        pre_q80 = quantile(pre_vals, 0.8)
        pre_low, pre_high = low_high(pre_vals)
        post_idx = list(range(i, min(m, i + 7)))
        if len(post_idx) < 2:
            continue
        post_med = median([cv[k] for k in post_idx])
        if cv[i] < pre_q80 * 1.10:
            continue
        if post_med < pre_med * 1.15:
            continue
        cands.append((i, pre_vals, pre_med, pre_q80, pre_low, pre_high))
        if len(cands) >= 100:
            break

    # Phase 1: spike (elevated block, then recovery).
    for (i, pre_vals, pre_med, pre_q80, pre_low, pre_high) in cands:
        # Skip a candidate whose earlier window straddles a change of its
        # own: its "earlier level" is then a mix of two levels and any
        # block test built on it is meaningless. Compare the operating
        # levels of the two halves, not their medians: in a two-level
        # series the median of a half swings between the levels with the
        # local mix, while the levels themselves stay put.
        half = len(pre_vals) // 2
        if half >= 3:
            e_low, e_high = low_high(pre_vals[:half])
            l_low, l_high = low_high(pre_vals[half:])
            if (e_low > 0 and l_low > 0 and e_high > 0 and l_high > 0
                    and (l_high / e_high > 1.25 or e_high / l_high > 1.25
                         or l_low / e_low > 1.25 or e_low / l_low > 1.25)):
                continue
        thr_gen = max(pre_med * 1.15, pre_high * 1.15)
        on0 = first_elevated(ct, cv, ct[i] - 7.0, ct[i] + 7.0, thr_gen)
        i0 = i if on0 is None else bisect.bisect_left(ct, on0)
        sp = spike_from(ct, cv, i0, pre_med, pre_low, pre_high)
        if sp is not None:
            return confirm(ts, vs, at, av, ct, cv, "spike_recovery", sp,
                           pre_med)

    # Phase 2: sustained rise (continuous hinge: flat, then climbing).
    r_on = rise_from(ct, cv)
    if r_on is not None:
        pre = [v for t, v in zip(ct, cv) if t < r_on]
        pre_med = median(pre) if pre else 0.0
        return confirm(ts, vs, at, av, ct, cv, "sustained_rise", r_on,
                       pre_med)

    # Phase 3: step (abrupt move to a persistent higher plateau).
    for (i, pre_vals, pre_med, pre_q80, pre_low, pre_high) in cands:
        st = step_from(ct, cv, i, pre_vals, pre_med, pre_q80, pre_low,
                       pre_high)
        if st is not None:
            return confirm(ts, vs, at, av, ct, cv, "step_stable", st,
                           pre_med)

    # Rule C: a departure only at the very end, too short to confirm.
    if rule_c_tail(at, ct, cv):
        return "insufficient_data", None

    return "no_change", None


def confirm(ts, vs, at, av, ct, cv, label, onset, pre_med):
    """Confirmation requirements + rule C; may relabel the finding."""
    onset = min(max(onset, ts[0]), ts[-1])
    pre_act = [t for t in at if t < onset]
    post_act = [t for t in at if t >= onset]
    if len(pre_act) < 5 or (pre_act and pre_act[-1] - pre_act[0] < 8.0):
        return "no_change", None
    if len(post_act) < 7 or (post_act and post_act[-1] - post_act[0] < 14.0):
        tail = [v for t, v in zip(ct, cv) if t >= onset]
        # A decaying tail is a restart transient, not a departure.
        if 2 <= len(tail) <= 5:
            if median(tail[-2:]) < pre_med * 1.15:
                return "no_change", None
            # A return to an earlier high regime is not a departure.
            pre_q90 = quantile([v for t, v in zip(ct, cv) if t < onset],
                               0.9)
            if pre_q90 > 0 and 0.8 * pre_q90 <= median(tail) <= 1.25 * pre_q90:
                return "no_change", None
        return "insufficient_data", None
    return label, onset


# ------------------------------------------------------------------ main ----

def process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        ts = [float(x) for x in data["timestamps"]]
        vs = [float(x) for x in data["values"]]
    except Exception:
        _write(out_path, "insufficient_data", None)
        return
    if len(ts) != len(vs) or len(ts) < 4:
        _write(out_path, "insufficient_data", None)
        return
    try:
        label, onset = classify(ts, vs)
    except Exception:
        label, onset = "insufficient_data", None
    _write(out_path, label, onset)


def _write(out_path, label, onset):
    if label in CHANGES:
        if onset is None or not math.isfinite(onset):
            label, onset = "insufficient_data", None
    else:
        onset = None
    obj = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, separators=(",", ":")) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
