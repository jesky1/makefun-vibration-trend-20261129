#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads every .in file in MAKEFUN_INPUT_DIR (default /input), each a JSON
line {"timestamps": [...], "values": [...]}, and writes a JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output). Python 3.13 stdlib only.

Method: log10 amplitudes; split off low floor readings logged while the
sensor is inactive (largest log-gap below the median, guarded so a real
low plateau is not mistaken for floor); drop isolated glitches; then
work on time-binned medians of the clean active readings to classify
sustained_rise / step_stable / spike_recovery / no_change, applying
the brief's rules A, B and C for insufficient_data. Onsets come from a
changepoint scan (step/spike) or a threshold crossing blended with a
log-space extrapolation back to the pre-change level (rise).
"""

import json
import math
import os
import sys
from statistics import median

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def med(xs):
    return median(xs)


def floor_split(t, lg):
    """Return a list: True where the reading is active (not floor).

    The floor is the lowest cluster, separated from the next cluster by
    a log gap. A candidate gap must leave a sizeable high cluster, the
    low cluster must be far below the high one and tight (a spike's gap
    leaves a wide low cluster of baseline readings, a glitch's gap a
    tiny high cluster), and a big low cluster is floor only when it is
    very low in absolute terms or the high cluster spans >= 14 days
    (a spike's high cluster is short). A single contiguous low block
    that is not very low and is followed by >= 14 days of readings is
    kept as a low plateau of a real step.
    """
    n = len(lg)
    order = sorted(range(n), key=lambda i: lg[i])
    s = [lg[i] for i in order]
    best = None
    for k in range(n - 1):
        gap = s[k + 1] - s[k]
        if gap < 0.15:
            continue
        high_n = n - k - 1
        if high_n < 5 or high_n < 0.04 * n:
            continue
        low = s[:k + 1]
        high = s[k + 1:]
        if med(low) > med(high) - 0.52:  # low not far enough below high
            continue
        if low[-1] - low[0] > 1.0:  # low cluster too wide: not a floor
            continue
        if best is None or gap > best[0]:
            best = (gap, k)
    if best is None:
        return [True] * n
    gap, k = best
    low_idx = set(order[:k + 1])
    low_med = med(s[:k + 1])
    high_ts = [t[i] for i in range(n) if i not in low_idx]
    high_span = max(high_ts) - min(high_ts) if high_ts else 0.0
    if low_med > -0.886 and high_span < 14:  # low not tiny, high short
        return [True] * n
    lt = [t[i] for i in low_idx]
    lo_t, hi_t = min(lt), max(lt)
    # Interleaved only when several high readings fall inside the low
    # block's time range (a lone glitch inside it does not count).
    n_in = sum(1 for i in range(n)
               if i not in low_idx and lo_t < t[i] < hi_t)
    interleaved = n_in >= 3 or n_in > 0.1 * max(1, n - len(low_idx))
    if not interleaved:
        post = [i for i in range(n)
                if i not in low_idx and t[i] > hi_t]
        if post and t[post[-1]] - t[post[0]] >= 14:
            high_med = med([lg[i] for i in range(n) if i not in low_idx])
            if low_med > high_med - 0.82:  # ratio >= ~0.15: a plateau
                return [True] * n
    # A low cluster that itself trends strongly upward is the early part
    # of a rise, not a floor (a sampling gap inside the rise can look
    # like a floor boundary in the sorted values). Only when the gap is
    # small and the low level is not tiny in absolute terms: a real
    # floor cluster is wide in value, so its thirds can differ by chance.
    low_ts = sorted((t[i], lg[i]) for i in low_idx)
    if gap < 0.5 and low_med > -0.886 and len(low_ts) >= 9:
        third = len(low_ts) // 3
        first = med([x[1] for x in low_ts[:third]])
        last = med([x[1] for x in low_ts[-third:]])
        if last - first > 0.12:
            return [True] * n
    return [i not in low_idx for i in range(n)]


def remove_glitches(t, lg):
    """Drop isolated readings far from both neighbouring medians."""
    n = len(lg)
    keep = [True] * n
    for i in range(n):
        pre = lg[max(0, i - 3):i]
        post = lg[i + 1:min(n, i + 4)]
        if len(pre) >= 2 and len(post) >= 2:
            mp, mq = med(pre), med(post)
            if (abs(lg[i] - mp) > 0.45 and abs(lg[i] - mq) > 0.45
                    and abs(mp - mq) < 0.25):
                keep[i] = False
        elif len(pre) >= 2 or len(post) >= 2:
            m = med(pre) if len(pre) >= 2 else med(post)
            if abs(lg[i] - m) > 0.7:
                keep[i] = False
    return ([t[i] for i in range(n) if keep[i]],
            [lg[i] for i in range(n) if keep[i]])


def trend_bins(t, lg):
    """Time-binned medians of the clean series: [(tau, level_log)]."""
    span = t[-1] - t[0]
    bw = min(10.0, max(3.0, span / 12.0))
    step = bw / 2.0
    out = []
    start = t[0]
    while start <= t[-1]:
        vals = [lg[i] for i in range(len(t))
                if start <= t[i] < start + bw]
        if len(vals) >= 2:
            out.append((start + bw / 2.0, med(vals)))
        start += step
    return out


def rolling_max(t, lg, k):
    """Highest rolling median of k readings (catches dense spikes)."""
    best, best_t = None, None
    for i in range(len(lg) - k + 1):
        m = med(lg[i:i + k])
        if best is None or m > best:
            best, best_t = m, med(t[i:i + k])
    return best, best_t


def best_split(t, lg, cand_idx):
    """Split (among candidate indices) maximising |median(post)-median(pre)|."""
    n = len(lg)
    best_k, best_d = -1, 0.0
    for k in cand_idx:
        if k < 4 or k > n - 3:
            continue
        if t[k - 1] - t[0] < 5 or t[-1] - t[k] < 5:
            continue
        d = abs(med(lg[k:]) - med(lg[:k]))
        if d > best_d:
            best_d, best_k = d, k
    return best_k, best_d


def linfit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None, None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


def rule_c(t_act, lg_act, ct, cl):
    """True when rule C applies: only a 2..5 reading elevated tail."""
    n = len(cl)
    for k in (5, 4, 3, 2):
        if n - k < 6:
            continue
        tail, pre = cl[n - k:], cl[:n - k]
        t_tail0 = ct[n - k]
        # Baseline = the recent level just before the tail, not the
        # whole history: at the end of a long rise the tail is high
        # only because everything before it rose too.
        recent = [cl[i] for i in range(n - k) if ct[i] >= t_tail0 - 14]
        if len(recent) < 3:
            recent = cl[max(0, n - k - 10):n - k]
        base = med(recent)
        if abs(med(pre) - base) > 0.10:
            continue
        if med(tail) <= base + 0.15 or min(tail) <= base + 0.08:
            continue
        # A decaying tail is a restart transient, not a change.
        if tail[0] > tail[-1] + 0.10 and tail[0] >= max(tail):
            continue
        # A return to an earlier high regime is not a change either.
        early = med(cl[:max(3, n // 4)])
        if early > base + 0.15 and abs(med(tail) - early) < 0.10:
            continue
        # Time test on full active timestamps (glitches kept).
        first_tail_t = ct[n - k]
        pre_act = [x for x in t_act if x < first_tail_t]
        tail_act = [x for x in t_act if x >= first_tail_t]
        if not pre_act or not tail_act:
            continue
        mid = (pre_act[-1] + tail_act[0]) / 2.0
        if t_act[-1] - mid < 7.0:
            return True
    return False


def elevated_run(ct, cl, e, mx):
    """Longest run of clean readings above the midpoint between the early
    level and the peak: (count, span_days, i0, i1). A single reading
    dipping below the level does not break the run."""
    mid = (e + mx) / 2.0
    above = [i for i in range(len(cl)) if cl[i] > mid]
    if not above:
        return (0, 0.0, 0, 0)
    groups = [[above[0]]]
    for i in above[1:]:
        if i - groups[-1][-1] <= 2:
            groups[-1].append(i)
        else:
            groups.append([i])
    g = max(groups, key=len)
    return (len(g), ct[g[-1]] - ct[g[0]], g[0], g[-1])


def is_decaying(cl, i0, i1):
    """True when a run decays steadily (a restart transient, not a spike)."""
    seg = cl[i0:i1 + 1]
    if len(seg) < 3:
        return False
    drops = sum(1 for a, b in zip(seg, seg[1:]) if b < a)
    third = max(1, len(seg) // 3)
    first = med(seg[:third])
    last = med(seg[-third:])
    return drops >= 0.7 * (len(seg) - 1) and first - last > 0.05


def halfway_onset(ct, cl, k, pre_med, post_med):
    """Onset at the rising edge across the midpoint level that lies
    closest to the changepoint split (a transient can cross the level
    elsewhere, but the change's own edge is the one by the split)."""
    mid = (pre_med + post_med) / 2.0
    edges = []
    for i in range(1, len(cl)):
        if (cl[i] > mid and med(cl[i:min(len(cl), i + 3)]) > mid
                and cl[i - 1] <= mid):
            edges.append(i)
    if not edges:
        return (ct[k - 1] + ct[k]) / 2.0 if 0 < k < len(ct) else ct[0]
    ref = ct[k] if 0 <= k < len(ct) else ct[-1]
    i = min(edges, key=lambda j: abs(ct[j] - ref))
    return (ct[i - 1] + ct[i]) / 2.0


def rise_onset_fit(ct, cl, cv, bins, e):
    """Best boundary for a constant-then-rising model, fitted on the
    readings. Each candidate is scored by the better of its log-linear
    and value-linear post-fit totals (residuals in log space), so the
    model that fits the shape picks the boundary. The boundary is then
    refined: the post trend (fitted from the first persistent crossing
    of the pre-rise band) is extrapolated back to the pre-rise level,
    which is accurate for slow rises where both the SSE boundary and
    the band crossing itself land late; the extrapolation is skipped
    when the post trend is concave (its slope falls), which would bias
    it early. Falls back to the band crossing, then to the boundary."""
    import bisect
    n = len(ct)
    span = ct[-1] - ct[0]
    bw = min(10.0, max(3.0, span / 12.0))
    p1 = [0.0] * (n + 1)
    p2 = [0.0] * (n + 1)
    for i, x in enumerate(cl):
        p1[i + 1] = p1[i] + x
        p2[i + 1] = p2[i] + x * x
    st = [0.0] * (n + 1)
    stt = [0.0] * (n + 1)
    sl = [0.0] * (n + 1)
    stl = [0.0] * (n + 1)
    sll = [0.0] * (n + 1)
    sv = [0.0] * (n + 1)
    stv = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        ti, li, vi = ct[i], cl[i], cv[i]
        st[i] = st[i + 1] + ti
        stt[i] = stt[i + 1] + ti * ti
        sl[i] = sl[i + 1] + li
        stl[i] = stl[i + 1] + ti * li
        sll[i] = sll[i + 1] + li * li
        sv[i] = sv[i + 1] + vi
        stv[i] = stv[i + 1] + ti * vi

    def lsq(sx, sxx, sy, sxy, m):
        den = m * sxx - sx * sx
        if den == 0 or m == 0:
            return None, None
        b = (m * sxy - sx * sy) / den
        return (sy - b * sx) / m, b

    def val_sse(k, a2, b2):
        idx = list(range(k, n))
        if len(idx) > 2000:
            idx = idx[::len(idx) // 2000]
        s = 0.0
        for i in idx:
            pred = a2 + b2 * ct[i]
            if pred <= 0:
                return None
            s += (cl[i] - math.log10(pred)) ** 2
        if len(idx) < n - k:
            s *= (n - k) / len(idx)
        return s

    starts = sorted({tau - bw / 2.0 for tau, _ in bins})
    best = None
    for tb in starts:
        k = bisect.bisect_left(ct, tb)
        if k < 6 or n - k < 7:
            continue
        if ct[k - 1] - ct[0] < 10 or ct[-1] - ct[k] < 14:
            continue
        pre_levels = [mm for tau, mm in bins if tau < tb]
        pre = med(pre_levels) if pre_levels else e
        sse_pre = p2[k] - 2 * pre * p1[k] + k * pre * pre
        m = n - k
        a1, b1 = lsq(st[k], stt[k], sl[k], stl[k], m)
        if a1 is None:
            continue
        s_log = (sll[k] - 2 * a1 * sl[k] - 2 * b1 * stl[k]
                 + m * a1 * a1 + 2 * a1 * b1 * st[k]
                 + b1 * b1 * stt[k])
        tot = sse_pre + s_log
        model = 0  # 0 = log-linear, 1 = value-linear
        a2, b2 = lsq(st[k], stt[k], sv[k], stv[k], m)
        if a2 is not None and b2:
            s_val = val_sse(k, a2, b2)
            if s_val is not None and sse_pre + s_val < tot:
                tot = sse_pre + s_val
                model = 1
        if best is None or tot < best[0]:
            best = (tot, tb, k, pre, model)
    if best is None:
        return None
    _, tb, k, pre, model = best
    # Pre-rise band from the first quarter of the series.
    early = [cl[i] for i in range(n) if ct[i] <= ct[0] + 0.25 * span]
    early_vals = sorted(early) if early else sorted(cl[:k])
    band_top = early_vals[min(len(early_vals) - 1,
                              int(0.9 * len(early_vals)))]
    # First persistent crossing of the band (next-5 median above it).
    tc = None
    for i in range(n - 1):
        if cl[i] > band_top:
            continue
        nxt = cl[i + 1:min(n, i + 6)]
        if (len(nxt) >= 3 and med(nxt) > band_top
                and sum(1 for x in nxt if x > band_top) >= 4):
            tc = (ct[i] + ct[i + 1]) / 2.0
            break
    # Extrapolate the post trend back to the pre-rise level. The
    # crossing used here is a 10% rise above the pre level, so the
    # window is safely past the onset (a tight band can be crossed
    # early by correlated noise, which would dilute the fitted slope).
    te = None
    ext_band = pre + 0.041  # log10(1.10)
    tc_ext = None
    for i in range(n - 1):
        if cl[i] > ext_band:
            continue
        nxt = cl[i + 1:min(n, i + 6)]
        if (len(nxt) >= 3 and med(nxt) > ext_band
                and sum(1 for x in nxt if x > ext_band) >= 4):
            tc_ext = (ct[i] + ct[i + 1]) / 2.0
            break
    if tc_ext is not None:
        j0 = bisect.bisect_left(ct, tc_ext)
        j1 = bisect.bisect_left(ct, tc_ext + 45.0)
        if j1 - j0 >= 8 and j1 > j0 + 4:
            wt = ct[j0:j1]
            wl = cl[j0:j1]
            wv = cv[j0:j1]
            wm = len(wt)
            mt = sum(wt) / wm
            ml = sum(wl) / wm
            sxx = sum((x - mt) ** 2 for x in wt)
            if sxx > 0:
                b1 = sum((x - mt) * (y - ml)
                         for x, y in zip(wt, wl)) / sxx
                a1 = ml - b1 * mt
                r_log = sum((y - (a1 + b1 * x)) ** 2
                            for x, y in zip(wt, wl)) / wm
                mv = sum(wv) / wm
                b2 = sum((x - mt) * (y - mv)
                         for x, y in zip(wt, wv)) / sxx
                a2 = mv - b2 * mt
                r_val = None
                if b2 > 0:
                    r_val = sum((y - math.log10(max(1e-9, a2 + b2 * x))) ** 2
                                for x, y in zip(wt, wl)) / wm
                # Extrapolate under both models; take the one closer to
                # the SSE boundary (an independent estimate). The
                # short-window residuals are near-tied and flip on
                # noise, so they cannot pick the model.
                cands = []
                for use_log, a, b, r in ((True, a1, b1, r_log),
                                         (False, a2, b2,
                                          r_val if r_val is not None
                                          else 1e9)):
                    if b <= 0 or r >= 0.002:
                        continue
                    half = (j1 - j0) // 2
                    ys = wl if use_log else wv

                    def half_slope(lo, hi):
                        xs = wt[lo:hi]
                        zs = ys[lo:hi]
                        mx = sum(xs) / len(xs)
                        mz = sum(zs) / len(zs)
                        den = sum((x - mx) ** 2 for x in xs)
                        if den <= 0:
                            return 0.0
                        return sum((x - mx) * (z - mz)
                                   for x, z in zip(xs, zs)) / den

                    s1 = half_slope(0, half)
                    s2 = half_slope(half, wm)
                    # A non-positive first-half slope means the window
                    # still straddles the onset: do not extrapolate.
                    if s1 <= 0 or s2 < 0.7 * s1:
                        continue
                    cands.append((pre - a) / b if use_log
                                 else (10 ** pre - a) / b)
                if cands:
                    te = min(cands, key=lambda x: abs(x - tb))
    if te is not None and ct[0] <= te <= ct[-1] and abs(te - tb) <= 25:
        return te
    # Refine: last reading still inside the pre-rise band, near tb.
    refined = None
    for i in range(n - 1):
        if ct[i] < tb - 14 or ct[i] > tb + 14:
            continue
        if cl[i] > band_top:
            continue
        nxt = cl[i + 1:min(n, i + 6)]
        if (len(nxt) >= 3 and med(nxt) > band_top
                and sum(1 for x in nxt if x > band_top) >= 4):
            refined = (ct[i] + ct[i + 1]) / 2.0
    if refined is not None and abs(refined - tb) <= 10:
        return refined
    return tb


def confirmed(ct, onset):
    post = [x for x in ct if x >= onset]
    pre = [x for x in ct if x < onset]
    return (len(post) >= 7 and post[-1] - post[0] >= 14
            and len(pre) >= 6 and pre[-1] - pre[0] >= 10)


def classify(t, v):
    """Return (label, onset_time or None)."""
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    lg = [math.log10(x) for x in v]
    act = floor_split(t, lg)
    ta = [t[i] for i in range(n) if act[i]]
    la = [lg[i] for i in range(n) if act[i]]
    # Rules A and B (glitches still count as active readings).
    if len(ta) < 15 or ta[-1] - ta[0] < 14:
        return "insufficient_data", None
    ct, cl = remove_glitches(ta, la)
    if len(ct) < 15 or ct[-1] - ct[0] < 14:
        # Glitch removal alone must not flip A/B; fall back to active set.
        ct, cl = ta, la
    span = ct[-1] - ct[0]
    bw = min(10.0, max(3.0, span / 12.0))
    bins = trend_bins(ct, cl)
    if len(bins) < 3:
        return "no_change", None
    e_list = [m for tau, m in bins if tau <= ct[0] + 0.25 * span]
    l_list = [m for tau, m in bins if tau >= ct[-1] - 0.25 * span]
    e = med(e_list) if e_list else bins[0][1]
    l = med(l_list) if l_list else bins[-1][1]
    _peak = max(bins, key=lambda p: p[1])
    tau_mx, mx = _peak[0], _peak[1]
    rk = 5 if len(cl) >= 15 else 3
    rm, rtau = rolling_max(ct, cl, rk)
    if rm is not None and rm > mx:
        mx, tau_mx = rm, rtau
    total = l - e
    peak_excess = mx - max(e, l)
    cand = sorted({next((i for i in range(len(ct)) if ct[i] >= tau - bw / 2.0),
                       len(ct) - 1) for tau, _ in bins})
    k, d = best_split(ct, cl, cand)
    spike = (peak_excess > 0.10 and tau_mx < ct[0] + 0.85 * span
             and (mx - l) > 0.45 * (mx - e))
    if spike:
        cnt, rspan, i0, i1 = elevated_run(ct, cl, e, mx)
        if (cnt < 2 or rspan < 0.5 or is_decaying(cl, i0, i1)
                or med(cl[i0:i1 + 1]) <= e + 0.15):
            spike = False
    if (d <= 0.05 or total <= 0.03) and not spike:
        if rule_c(ta, la, ct, cl):
            return "insufficient_data", None
        return "no_change", None
    # --- spike: a mid-series peak that mostly recovers ---
    if spike:
        # Onset is the start of the elevated run: the midpoint of the
        # bracketing interval between the last pre-elevation reading
        # and the first elevated one.
        onset = (ct[i0 - 1] + ct[i0]) / 2.0 if i0 > 0 else ct[i0]
        if confirmed(ct, onset):
            return "spike_recovery", onset
        if rule_c(ta, la, ct, cl):
            return "insufficient_data", None
        return "no_change", None
    # --- rise or step: how concentrated is the jump around the split,
    # and does the level keep climbing afterwards (a rise) or stay flat? ---
    # Measure the local jump around the actual transition edge (the
    # halfway crossing), not around the scan split, which can sit days
    # past the transition and straddle the post-change level.
    pre_med = med(cl[:k]) if k > 0 else e
    post_med = med(cl[k:]) if k > 0 else l
    edge = halfway_onset(ct, cl, k, pre_med, post_med) if k > 0 else ct[0]
    pre7 = [cl[i] for i in range(len(ct)) if edge - 7 <= ct[i] < edge]
    post7 = [cl[i] for i in range(len(ct)) if edge <= ct[i] < edge + 7]
    if len(pre7) < 2:
        pre7 = [cl[i] for i in range(len(ct))
                if edge - 14 <= ct[i] < edge]
    if len(post7) < 2:
        post7 = [cl[i] for i in range(len(ct))
                 if edge <= ct[i] < edge + 14]
    local = abs(med(post7) - med(pre7)) if pre7 and post7 else 0.0
    ratio = local / max(total, d, 0.01)
    after_bins = [mm for tau, mm in bins if tau > edge + 7]
    post_rise = None
    if len(after_bins) >= 4:
        post_rise = med(after_bins[-2:]) - med(after_bins[:2])
    is_step = (ratio > 0.5
               and (post_rise is None
                    or post_rise <= max(0.06, 0.15 * total)))
    if is_step and k > 0:
        onset = edge
        if confirmed(ct, onset):
            return "step_stable", onset
        if rule_c(ta, la, ct, cl):
            return "insufficient_data", None
        return "no_change", None
    # --- sustained rise ---
    cv = [10 ** x for x in cl]
    onset = rise_onset_fit(ct, cl, cv, bins, e)
    if onset is None:
        onset = (ct[k - 1] + ct[k]) / 2.0 if k > 0 else ct[0]
    onset = min(max(onset, ct[0]), ct[-1])
    if confirmed(ct, onset):
        return "sustained_rise", onset
    if rule_c(ta, la, ct, cl):
        return "insufficient_data", None
    return "no_change", None


def solve_one(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    t = data["timestamps"]
    v = data["values"]
    if (not isinstance(t, list) or not isinstance(v, list)
            or len(t) != len(v) or len(t) < 1):
        raise ValueError("bad input arrays")
    if any((not isinstance(x, (int, float)) or not math.isfinite(x))
           for x in t + v):
        raise ValueError("non-finite input")
    if any(vv <= 0 for vv in v):
        raise ValueError("non-positive value")
    label, onset = classify(t, v)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        onset = round(float(onset), 4)
        onset = min(max(onset, t[0]), t[-1])
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not files:
        print("no .in files in %s" % in_dir, file=sys.stderr)
        return 2
    os.makedirs(out_dir, exist_ok=True)
    failed = 0
    for name in files:
        stem = name[:-3]
        try:
            ans = solve_one(os.path.join(in_dir, name))
        except Exception as exc:  # malformed input: fail loudly
            print("%s: %s" % (name, exc), file=sys.stderr)
            failed += 1
            continue
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(ans, separators=(",", ":")) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
