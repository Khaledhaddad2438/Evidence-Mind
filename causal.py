from __future__ import annotations
import math
import random

def _mean(v):
    return sum(v) / len(v)

def _corr(a, b):
    ma, mb = _mean(a), _mean(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va == 0 or vb == 0:
        return 0.0
    return cov / math.sqrt(va * vb)

def _solve(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            return None
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] for i in range(n)]

def _ols(X, y):
    m, k = len(X), len(X[0])
    XtX = [[sum(X[r][i] * X[r][j] for r in range(m)) for j in range(k)] for i in range(k)]
    Xty = [sum(X[r][i] * y[r] for r in range(m)) for i in range(k)]
    beta = _solve(XtX, Xty)
    if beta is None:
        return None
    resid = [y[r] - sum(beta[i] * X[r][i] for i in range(k)) for r in range(m)]
    return beta, sum(e * e for e in resid), resid

def _betacf(a, b, x, maxit=300, eps=3e-14, fpmin=1e-300):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = fpmin if abs(d) < fpmin else d
        c = 1.0 + aa / c
        c = fpmin if abs(c) < fpmin else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = fpmin if abs(d) < fpmin else d
        c = 1.0 + aa / c
        c = fpmin if abs(c) < fpmin else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h

def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(lbt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b

def _f_sf(F, d1, d2):
    if F <= 0:
        return 1.0
    return _betainc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * F))

def _residualize(v, Z):
    if not Z:
        m = _mean(v)
        return [x - m for x in v]
    X = [[1.0] + [z[i] for z in Z] for i in range(len(v))]
    fit = _ols(X, v)
    if fit is None:
        return None
    return fit[2]

def _granger(x, y, Z, p):
    rows_r, rows_u, target = [], [], []
    for t in range(p, len(y)):
        base = [1.0] + [y[t - i] for i in range(1, p + 1)]
        for z in Z:
            base += [z[t - i] for i in range(1, p + 1)]
        xl = [x[t - i] for i in range(1, p + 1)]
        rows_r.append(base)
        rows_u.append(base + xl)
        target.append(y[t])
    m = len(target)
    if m == 0:
        return None, None
    ku = len(rows_u[0])
    if m <= ku + 1:
        return None, None
    r = _ols(rows_r, target)
    u = _ols(rows_u, target)
    if r is None or u is None:
        return None, None
    rss_r, rss_u = r[1], u[1]
    if rss_u <= 1e-12:
        return None, None
    df2 = m - ku
    F = max(((rss_r - rss_u) / p) / (rss_u / df2), 0.0)
    return F, _f_sf(F, p, df2)

def _shift_pvalue(rx, ry, trials, rng):
    n = min(len(rx), len(ry))
    rx = rx[:n]
    ry = ry[:n]
    obs = abs(_corr(rx, ry))
    shifts = list(range(1, n))
    if len(shifts) > trials:
        shifts = rng.sample(shifts, trials)
    hits = 0
    for s in shifts:
        shifted = rx[s:] + rx[:s]
        if abs(_corr(shifted, ry)) >= obs:
            hits += 1
    return (hits + 1) / (len(shifts) + 1)

def causal_evidence(x, y, confounders=None, p=2, min_strength=0.3, alpha=0.05, shift_trials=200, seed=0):
    def fail(reason):
        return {'causal_candidate': False, 'verdict': 'الأدلة غير كافية: ' + reason,
                'partial_r': None, 'p_values': {}, 'checks': {}, 'failed': [reason]}
    try:
        xc = [float(v) for v in x]
        yc = [float(v) for v in y]
        Z = [[float(v) for v in z] for z in (confounders or [])]
    except Exception:
        return fail('قيم غير عددية')
    n = len(xc)
    if len(yc) != n or any(len(z) != n for z in Z):
        return fail('أطوال غير متساوية')
    if n < max(30, 5 * len(Z) + 20):
        return fail('عدد النقاط قليل')
    if max(xc) - min(xc) < 1e-12 or max(yc) - min(yc) < 1e-12:
        return fail('سلسلة ثابتة')
    rx = _residualize(xc, Z)
    ry = _residualize(yc, Z)
    if rx is None or ry is None:
        return fail('المتغيرات المشتركة متداخلة')
    r = _corr(rx, ry)
    raw = _corr(xc, yc)
    r_lag = _corr(rx[:-1], ry[1:]) if n > 10 else 0.0
    raw_lag = _corr(xc[:-1], yc[1:]) if n > 10 else 0.0
    is_lag = abs(r_lag) > abs(r)
    r_strength = r_lag if is_lag else r
    raw_strength = raw_lag if is_lag else raw
    p_perm_contemp = _shift_pvalue(rx, ry, shift_trials, random.Random(seed))
    p_perm_lag = _shift_pvalue(rx[:-1], ry[1:], shift_trials, random.Random(seed)) if n > 10 else 1.0
    p_perm = p_perm_lag if is_lag else p_perm_contemp
    _, p_xy = _granger(xc, yc, Z, p)
    _, p_yx = _granger(yc, xc, Z, p)
    if p_xy is None or p_yx is None:
        return fail('غير كاف لاختبار Granger')
    if is_lag:
        rx_s, ry_s = rx[:-1], ry[1:]
    else:
        rx_s, ry_s = rx, ry
    mid = len(rx_s) // 2
    r1_s = _corr(rx_s[:mid], ry_s[:mid])
    r2_s = _corr(rx_s[mid:], ry_s[mid:])
    checks = {
        'strength': abs(r_strength) >= min_strength,
        'significance': p_perm < alpha,
        'temporal_x_to_y': p_xy < alpha,
        'no_reverse_direction': p_yx >= alpha,
        'stable_sign': r1_s * r2_s > 0 and min(abs(r1_s), abs(r2_s)) >= min_strength / 2,
    }
    if Z:
        checks['confounders_not_explaining_all'] = abs(r_strength) >= 0.5 * abs(raw_strength)
    passed = all(checks.values())
    return {
        'causal_candidate': passed,
        'verdict': 'متسقة مع علاقة سببية، وليست دليلاً قاطعاً' if passed else 'الأدلة غير كافية',
        'partial_r': r,
        'partial_r_lag1': r_lag,
        'partial_r_strength': r_strength,
        'chosen_path': 'lag1' if is_lag else 'contemporaneous',
        'p_values': {'permutation': p_perm, 'permutation_contemp': p_perm_contemp,
                     'permutation_lag1': p_perm_lag, 'granger_x_to_y': p_xy, 'granger_y_to_x': p_yx},
        'checks': checks,
        'failed': [k for k, v in checks.items() if not v],
    }