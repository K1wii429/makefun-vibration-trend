from bisect import bisect_left, bisect_right
import json
import math
import os
from statistics import median


def quantile(vals, q):
    s = sorted(vals)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(pos)
    return s[lo] + (pos - lo) * (s[min(len(s) - 1, lo + 1)] - s[lo])


def mad_scale(vals, floor=0.03):
    if len(vals) < 2:
        return floor
    m = median(vals)
    return max(floor, 1.4826 * median([abs(x - m) for x in vals]))


def huber_loss(res, delta):
    hd = 0.5 * delta
    return sum(0.5 * r * r if (r := abs(x)) <= delta else delta * (r - hd) for x in res)


def find_active_mask(ts, ys):
    n = len(ys)
    s = sorted(ys)
    if n < 4 or s[-1] - s[0] < 0.7:
        return [True] * n
    ymin, span = s[0], s[-1] - s[0]
    gaps = sorted(((s[i + 1] - s[i], i) for i in range(n - 1) if s[i + 1] - s[i] >= 0.30), reverse=True)
    cands = [(0.5 * (s[i] + s[i + 1]), g) for g, i in gaps[:6]]
    nb, hist, inv = 48, [0] * 48, 48.0 / span
    for y in ys:
        hist[min(nb - 1, int((y - ymin) * inv))] += 1
    b = 2
    while b < nb - 2:
        lpk, rpk = max(hist[:b]), max(hist[b + 1 :])
        if lpk >= 4 and rpk >= 4 and hist[b] <= 0.10 * min(lpk, rpk):
            b0 = b
            while b + 1 < nb - 2 and hist[b + 1] <= 0.10 * min(max(hist[: b + 1]), max(hist[b + 2 :])):
                b += 1
            cands.append((ymin + 0.5 * (b0 + b + 1) * span / nb, 0.45))
        b += 1
    best = None
    for thr, gsc in cands:
        k = bisect_left(s, thr)
        nh = n - k
        if k == 0 or nh == 0:
            continue
        if (nh <= max(3, int(0.05 * n)) and k >= 4) or (nh <= max(5, int(0.08 * n)) and k >= 10):
            mr = cur = 0
            for y in ys:
                cur = cur + 1 if y >= thr else 0
                if cur > mr:
                    mr = cur
            if mr < 2:
                continue
        sep = s[k + nh // 4] - s[k // 2]
        if sep < 1.15:
            continue
        t_h0 = next(ts[i] for i, y in enumerate(ys) if y >= thr)
        t_h1 = next(ts[i] for i in range(n - 1, -1, -1) if ys[i] >= thr)
        inter = sum(1 for i, y in enumerate(ys) if y < thr and ts[i] > t_h0) >= max(2, int(0.08 * k))
        if (sep >= 1.85 and gsc >= 0.45) or (gsc >= 0.35 and (inter or t_h1 - t_h0 < 14.0)):
            sc = gsc + 0.25 * sep
            if best is None or sc > best[0]:
                best = (sc, thr)
    return [True] * n if best is None else [y >= best[1] for y in ys]


def detect_glitches(ys):
    n = len(ys)
    gl = [False] * n
    if n < 5:
        return gl
    thr = max(0.55, 5.5 * max(0.05, 1.4826 * median([abs(ys[i + 1] - ys[i]) for i in range(n - 1)])))
    ys_s = sorted(ys)
    iso = lambda v: bisect_right(ys_s, v + 0.15) - bisect_left(ys_s, v - 0.15) - 1 < 3
    for i in range(n):
        if 0 < i < n - 1:
            dl, dr = ys[i] - ys[i - 1], ys[i] - ys[i + 1]
            if dl * dr > 0 and min(abs(dl), abs(dr)) > thr:
                gl[i] = abs(ys[i] - median(ys[max(0, i - 3) : i] + ys[i + 1 : min(n, i + 4)])) > thr and iso(ys[i])
        else:
            adj, nb = (ys[1], ys[1 : min(n, 6)]) if i == 0 else (ys[-2], ys[max(0, n - 6) : n - 1])
            gl[i] = abs(ys[i] - adj) > thr and abs(ys[i] - median(nb)) > thr and iso(ys[i])
    return gl


def detect_restart_transients(ts, ys, rflags):
    n, tr, max_amp = len(ys), [False] * len(ys), 0.0
    for r in range(1, n):
        if not rflags[r]:
            continue
        t_r = ts[r]
        p0 = max(max(0, r - 20), bisect_left(ts, ts[r - 1] - 20.0, 0, r))
        pre = ys[p0:r] if r - p0 >= 3 else ys[max(0, r - 10) : r]
        s0 = bisect_left(ts, t_r + 3.5, r, n)
        s1 = bisect_right(ts, t_r + 20.0, s0, n)
        if not pre or s1 - s0 < 3:
            continue
        y_set = median(ys[s0:s1])
        b1 = bisect_right(ts, t_r + 4.5, r, n)
        if ys[r] > y_set + 0.12 and abs(y_set - median(pre)) < 0.25 and b1 > r and ys[r] >= max(ys[r:b1]) - 0.15:
            max_amp = max(max_amp, ys[r] - y_set)
            for j in range(r, b1):
                if ys[j] > y_set + 0.08:
                    tr[j] = True
    return tr, max_amp


def bin_series(ts, ys, max_bins=160):
    t0, span = ts[0], ts[-1] - ts[0]
    bw = max(1.0, span / max_bins) if span > 0 else 1.0
    inv, buckets = 1.0 / bw, {}
    for t, y in zip(ts, ys):
        bt, by = buckets.setdefault(int((t - t0) * inv), ([], []))
        bt.append(t)
        by.append(y)
    ks = sorted(buckets)
    return [median(buckets[b][0]) for b in ks], [median(buckets[b][1]) for b in ks], bw


def fit_huber_slope(xs, ys, delta):
    m = len(xs)
    if m < 4:
        return 0.0
    q = max(1, m // 3)
    dx = median(xs[-q:]) - median(xs[:q])
    b = (median(ys[-q:]) - median(ys[:q])) / dx if dx > 1e-9 else 0.0
    a = median(ys) - b * median(xs)
    for _ in range(8):
        sw = sx = sy = sxx = sxy = 0.0
        for x, y in zip(xs, ys):
            r = abs(y - (a + b * x))
            w = 1.0 if r <= delta else delta / r
            sw += w; sx += w * x; sy += w * y; sxx += w * x * x; sxy += w * x * y
        den = sw * sxx - sx * sx
        if den <= 1e-12:
            break
        b = (sw * sxy - sx * sy) / den
        a = (sy - b * sx) / sw
    return b


def fit_step_and_rise(tb, yb, k, delta):
    c1, t0, t_post, yp = median(yb[:k]), tb[k], tb[-1] - tb[k], yb[k:]
    pre_loss, c2_0 = huber_loss([y - c1 for y in yb[:k]], delta), median(yp)
    st0 = (pre_loss + huber_loss([y - c2_0 for y in yp], delta), k, c1, c2_0, 0.0) if c2_0 > c1 else None
    stw = None
    for frac in (0.10, 0.20, 0.32, 0.45):
        w = frac * t_post
        if w < 2.0 or t_post - w < max(7.0, 0.45 * t_post):
            continue
        plat = [yb[j] for j in range(k, len(tb)) if tb[j] >= t0 + w]
        rv = [yb[j] for j in range(k, len(tb)) if tb[j] < t0 + w]
        if len(plat) < 3 or len(rv) < 3:
            continue
        c2 = median(plat)
        d = c2 - c1
        if d <= 0.0 or sum(1 for y in rv if c1 + 0.15 * d <= y <= c2 - 0.15 * d) < 2:
            continue
        loss = pre_loss + huber_loss([yb[j] - (c1 + d * ((tb[j] - t0) / w) if tb[j] - t0 < w else c2) for j in range(k, len(tb))], delta)
        if stw is None or loss < stw[0]:
            stw = (loss, k, c1, c2, w)
    rmap = {}
    if t_post > 1e-6:
        us = [max(0.0, tb[j] - t0) / t_post for j in range(k, len(tb))]
        for kind, p in (("pow", 0.5), ("pow", 1.0), ("pow", 2.0), ("exp", 1.0)):
            if kind == "exp":
                vals = [(y - c1) / u for y, u in zip(yp, us) if u >= 0.35]
                b = max(0.0, median(vals)) if vals else 0.0
                if b > 0.0:
                    rmap[(kind, p)] = (pre_loss + huber_loss([(y - c1) - b * u for y, u in zip(yp, us)], delta), k, c1, b, (kind, p))
            else:
                ups = [u ** p for u in us]
                vals = [(math.exp(min(15.0, y - c1)) - 1.0) / up for y, u, up in zip(yp, us, ups) if u >= 0.35]
                amp = max(0.0, median(vals)) if vals else 0.0
                if amp > 0.0:
                    rmap[(kind, p)] = (pre_loss + huber_loss([(y - c1) - math.log1p(amp * up) for y, up in zip(yp, ups)], delta), k, c1, amp, (kind, p))
    return st0, stw, rmap


def find_best_spike(tb, yb, c0, delta, is_elig):
    m = len(tb)
    if m < 8:
        return None
    pref = [0.0] * (m + 1)
    for i, y in enumerate(yb):
        pref[i + 1] = pref[i] + y
    peaks = []
    for val, idx in sorted(((0.5 * (yb[i] + yb[i + 1]) - c0, i) for i in range(3, m - 3)), reverse=True):
        if val < 0.14 or len(peaks) >= 10:
            break
        if all(abs(idx - p) >= 3 for p in peaks):
            peaks.append(idx)
    best, seen = None, set()

    def scan_k(k, e_rng, use_pref):
        nonlocal best
        if not is_elig(0.5 * (tb[k - 1] + tb[k])):
            return
        pre_y = yb[:k]
        c_pre, sig_pre, q88 = median(pre_y), mad_scale(pre_y, 0.03), quantile(pre_y, 0.88)
        pre_loss, m_pre = huber_loss([y - c_pre for y in pre_y], delta), pref[k] / k
        for e in e_rng:
            if (k, e) in seen or tb[e - 1] - tb[k] < 1.2:
                continue
            seen.add((k, e))
            if use_pref and ((m_spk := (pref[e] - pref[k]) / (e - k)) - m_pre < 0.14 or m_spk - (pref[m] - pref[e]) / (m - e) < 0.10):
                continue
            spk_y, tail_y = yb[k:e], yb[e:]
            c_spk = median(spk_y)
            elev = c_spk - c_pre
            if elev < max(0.22, 3.5 * sig_pre) or c_spk - q88 < max(0.12, 2.0 * sig_pre):
                continue
            c_tail = median(tail_y)
            if (c_spk - c_tail) / elev < 0.52 or (c_spk - quantile(tail_y, 0.85)) / elev < 0.38:
                continue
            loss = pre_loss + huber_loss([y - c_spk for y in spk_y], delta) + huber_loss([y - c_tail for y in tail_y], delta)
            if best is None or loss < best[0]:
                best = (loss, k, e, c_pre, c_spk)

    for p in peaks:
        kl, kh, el, eh = max(3, p - 30), min(m - 3, p + 1), max(5, p + 1), min(m - 1, p + 35)
        for k in range(kl, kh, max(1, (kh - kl) // 16)):
            scan_k(k, range(max(k + 2, el), eh, max(1, (eh - el) // 16)), True)
    if best:
        _, kb, eb, _, _ = best
        for k in range(max(3, kb - 3), min(m - 3, kb + 4)):
            scan_k(k, range(max(k + 2, eb - 3), min(m - 1, eb + 4)), False)
    return best


def detect_rule_c_tail(t_act, y_act, clean_idx, rflags, max_tr_amp):
    m = len(clean_idx)
    if m < 10:
        return None
    ref_n = max(6, m - 7)
    _, rb_y, _ = bin_series([t_act[i] for i in clean_idx[:ref_n]], [y_act[i] for i in clean_idx[:ref_n]], 120)
    med_pre, sig_pre, q92 = median(rb_y), mad_scale(rb_y, 0.04), quantile(rb_y, 0.92)
    thr = max(med_pre + max(0.20, 3.2 * sig_pre), q92 + max(0.08, 1.5 * sig_pre))
    k = 0
    for j in range(m - 1, -1, -1):
        if y_act[clean_idx[j]] >= thr:
            k += 1
        else:
            break
    if not (2 <= k <= 5) or (fi := clean_idx[m - k]) == 0 or t_act[-1] - 0.5 * (t_act[fi - 1] + t_act[fi]) >= 7.0:
        return None
    tail_y = [y_act[i] for i in clean_idx[m - k :]]
    med_tail = median(tail_y)
    if med_tail < max(med_pre + max(0.25, 4.0 * sig_pre), q92 + max(0.12, 2.0 * sig_pre)):
        return None
    if rflags[fi] and (tail_y[-1] < tail_y[0] - 0.05 or (max_tr_amp > 0.0 and med_tail - med_pre <= 1.25 * max_tr_amp and tail_y[-1] <= tail_y[0] + 0.03)):
        return None
    return fi


def refine_onset_step(t_act, y_act, clean_idx, coarse_t, c1, c2, window=8.0):
    tc = [t_act[i] for i in clean_idx]
    pl, ph = max(1, bisect_left(tc, coarse_t - window)), min(len(clean_idx), bisect_right(tc, coarse_t + window))
    best = None
    for p in range(pl, ph, max(1, (ph - pl) // 80)):
        idx = clean_idx[p]
        if idx < 6 or len(t_act) - idx < 7 or t_act[idx - 1] - t_act[0] < 9.5 or t_act[-1] - t_act[idx] < 12.5:
            continue
        err = sum(abs(y_act[clean_idx[q]] - c1) for q in range(max(0, p - 12), p)) + sum(abs(y_act[clean_idx[q]] - c2) for q in range(p, min(len(clean_idx), p + 12)))
        if best is None or err < best[0]:
            best = (err, 0.5 * (t_act[idx - 1] + t_act[idx]))
    return best[1] if best is not None else coarse_t


def analyze(ts, vs):
    ys = [math.log(v) for v in vs]
    act_orig = [i for i, a in enumerate(find_active_mask(ts, ys)) if a]
    if len(act_orig) < 15:
        return "insufficient_data", None
    t_act, y_act = [ts[i] for i in act_orig], [ys[i] for i in act_orig]
    if t_act[-1] - t_act[0] < 14.0:
        return "insufficient_data", None
    n_act = len(t_act)
    gap_thr = max(2.5, 4.0 * median([t_act[i] - t_act[i - 1] for i in range(1, n_act)]))
    rflags = [False] + [act_orig[i] - act_orig[i - 1] > 1 or t_act[i] - t_act[i - 1] >= gap_thr for i in range(1, n_act)]
    gl = detect_glitches(y_act)
    clean_idx = [i for i in range(n_act) if not gl[i]]
    if len(clean_idx) < 13:
        return "no_change", None
    tr, max_tr_amp = detect_restart_transients(t_act, y_act, rflags)
    fit_idx = [i for i in clean_idx if not tr[i]]
    if len(fit_idx) < 13:
        fit_idx = clean_idx
    rule_c_i = detect_rule_c_tail(t_act, y_act, clean_idx, rflags, max_tr_amp)
    t_fit, y_fit = [t_act[i] for i in fit_idx], [y_act[i] for i in fit_idx]
    tb, yb, bw = bin_series(t_fit, y_fit, 160)
    m = len(tb)
    if m < 6:
        return ("insufficient_data", None) if rule_c_i is not None else ("no_change", None)
    c0, sig_all = median(yb), mad_scale(yb, 0.03)
    sig_diff = mad_scale([yb[i + 1] - yb[i] for i in range(m - 1)], 0.03) / math.sqrt(2.0)
    delta = max(0.08, 1.5 * min(sig_all, max(sig_diff, 0.04)))
    loss_flat = huber_loss([y - c0 for y in yb], delta)
    is_elig = lambda tc: 6 <= (ix := bisect_left(t_act, tc)) <= n_act - 7 and t_act[ix - 1] - t_act[0] >= 9.5 and t_act[-1] - t_act[ix] >= 12.5

    st0 = stw = None
    rmap_best, stride = {}, max(1, m // 80)

    def eval_k(k):
        nonlocal st0, stw
        a0, aw, rm = fit_step_and_rise(tb, yb, k, delta)
        if a0 and (st0 is None or a0[0] < st0[0]):
            st0 = a0
        if aw and (stw is None or aw[0] < stw[0]):
            stw = aw
        for key, val in rm.items():
            if key not in rmap_best or val[0] < rmap_best[key][0]:
                rmap_best[key] = val

    for k in range(3, m - 3, stride):
        if is_elig(0.5 * (tb[k - 1] + tb[k])):
            eval_k(k)
    if stride > 1:
        for k in sorted({k for o in [st0, stw, *rmap_best.values()] if o for k in range(max(3, o[1] - stride), min(m - 3, o[1] + stride + 1)) if is_elig(0.5 * (tb[k - 1] + tb[k]))}):
            eval_k(k)

    best_step = stw if (stw and (st0 is None or stw[0] < 0.78 * st0[0])) else st0
    best_rise = min(rmap_best.values(), key=lambda v: v[0] * (1.22 if v[4] == ("pow", 2.0) else 1.0), default=None)
    tb_sp, yb_sp, bw_sp = bin_series(t_fit, y_fit, 450) if (t_fit[-1] - t_fit[0] > 160.0) else (tb, yb, bw)
    lf_sp = loss_flat if tb_sp is tb else huber_loss([y - median(yb_sp) for y in yb_sp], delta)
    best_spike = find_best_spike(tb_sp, yb_sp, median(yb_sp), delta, is_elig)

    pers = None
    if best_step or best_rise:
        closs = min(best_step[0] if best_step else 1e18, best_rise[0] if best_rise else 1e18)
        k = best_rise[1] if (best_rise and (not best_step or best_rise[0] < best_step[0])) else best_step[1]
        pre_y, post_y = yb[:k], yb[k:]
        c_pre, sig_pre = median(pre_y), mad_scale(pre_y, 0.03)
        gain, env_gain, low_gain = median(post_y) - c_pre, quantile(post_y, 0.85) - quantile(pre_y, 0.88), quantile(post_y, 0.20) - quantile(pre_y, 0.20)
        red = (loss_flat - closs) / max(loss_flat, 1e-9)
        all_up = low_gain >= max(0.15, 1.2 * sig_pre) and env_gain >= max(0.20, 1.6 * sig_pre)
        ok = gain >= max(0.16, 2.5 * sig_pre) and env_gain >= max(0.10, 1.6 * sig_pre) and red >= (0.12 if all_up else 0.26)
        if ok and rule_c_i is not None:
            pt = [yb[j] for j in range(k, m) if tb[j] < t_act[rule_c_i] - 0.5 * bw]
            ok = bool(pt) and median(pt) - c_pre >= max(0.14, 2.2 * sig_pre)
        if ok:
            t0, t_post = tb[k], tb[-1] - tb[k]
            ey = [yb[j] for j in range(k, m) if tb[j] - t0 <= 0.35 * t_post]
            my = [yb[j] for j in range(k, m) if 0.25 * t_post <= tb[j] - t0 <= 0.65 * t_post]
            ly = [yb[j] for j in range(k, m) if tb[j] - t0 >= 0.65 * t_post]
            lt = [tb[j] - t0 for j in range(k, m) if tb[j] - t0 >= 0.35 * t_post]
            lv = [yb[j] for j in range(k, m) if tb[j] - t0 >= 0.35 * t_post]
            tot = (median(ly) if ly else median(post_y)) - c_pre
            lj = (median(ly) - median(my)) if (ly and my) else 0.0
            hj = (median(ly) - median(ey)) if (ly and ey) else 0.0
            sg = fit_huber_slope(lt, lv, delta) * (0.65 * t_post)
            beats = best_rise and best_step and best_rise[0] < best_step[0] * 0.97
            rising = lj >= max(0.08, 0.14 * tot) and sg >= max(0.08, 0.14 * tot) and hj >= max(0.12, 0.22 * tot)
            if best_rise and (beats or rising) and sg > 0.06 and lj > 0.05:
                kr, c1_r, rkey = best_rise[1], best_rise[2], best_rise[4]
                if rkey == ("exp", 1.0):
                    tthr = c1_r + max(0.06, 1.8 * mad_scale(yb[:kr], 0.03))
                    while kr + 4 < m and median(yb[kr : kr + 3]) <= tthr and is_elig(0.5 * (tb[kr] + tb[kr + 1])):
                        kr += 1
                pers = ("sustained_rise", 0.5 * (tb[kr - 1] + tb[kr]), best_rise[0])
            elif best_step:
                ks, c1, c2, w = best_step[1], best_step[2], best_step[3], best_step[4]
                ct = 0.5 * (tb[ks - 1] + tb[ks])
                pers = ("step_stable", refine_onset_step(t_act, y_act, clean_idx, ct, c1, c2) if w == 0.0 else ct, best_step[0])

    spk = None
    if best_spike:
        sl, ks, ke, c_pre, c_spk = best_spike
        t0, t1 = tb_sp[ks] - 0.5 * bw_sp, tb_sp[ke - 1] + 0.5 * bw_sp
        if bisect_right(t_fit, t1) - bisect_left(t_fit, t0) >= 3 and len(t_fit) - bisect_right(t_fit, t1) >= 3 and (lf_sp - sl) / max(lf_sp, 1e-9) >= 0.25:
            ot = refine_onset_step(t_act, y_act, clean_idx, 0.5 * (tb_sp[ks - 1] + tb_sp[ks]), c_pre, c_spk)
            spk = ("spike_recovery", ot, sl * (len(tb) / len(tb_sp)))

    if spk and (pers is None or spk[2] < pers[2] * 0.95):
        return spk[0], max(ts[0], min(ts[-1], spk[1]))
    if pers:
        return pers[0], max(ts[0], min(ts[-1], pers[1]))
    return ("insufficient_data", None) if rule_c_i is not None else ("no_change", None)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.load(f)
            label, onset = analyze(data["timestamps"], data["values"])
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as f:
                json.dump({"label": label, "onset_time": None if onset is None else round(float(onset), 4)}, f, separators=(",", ":"))
                f.write("\n")


if __name__ == "__main__":
    main()
