"""numba port of glmnet 5.2's dense two-class binomial path solver (glmnetpp), with intercept, no offset and ``standardize = FALSE``."""
from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def _dot(a, b):
    s = 0.0
    for i in range(a.shape[0]):
        s += a[i] * b[i]
    return s


@njit(cache=True, fastmath=True)
def lognet_path(XT, y, w, ju, vp, beta, flmin, nlam, ulam, thr, maxit, pmin,
                mnlam, fdev, devmax, big):
    """Binomial elastic-net path on the centred (p, n) matrix ``XT``, returning (lmu, a0, b, dev, alm, jerr, nlp)."""
    ni, no = XT.shape
    omb = 1.0 - beta
    alf = 1.0
    if flmin < 1.0:
        eqs = max(1e-6, flmin)
        alf = eqs ** (1.0 / (nlam - 1.0))
    mnl = min(mnlam, nlam)
    fmax = math.log(1.0 / pmin - 1.0)
    fmin = -fmax
    vmin = (1.0 + pmin) * pmin * (1.0 - pmin)

    b = np.zeros(ni)
    bs = np.zeros(ni)
    b0 = 0.0
    bs0 = 0.0
    xv = np.zeros(ni)
    q = np.empty(no)
    v = np.empty(no)
    r = np.empty(no)
    q0 = _dot(w, y)
    jerr = 0
    a0_out = np.zeros(nlam)
    b_out = np.zeros((ni, nlam))
    dev_out = np.zeros(nlam)
    alm_out = np.zeros(nlam)
    if q0 <= pmin or q0 >= 1.0 - pmin:
        return 0, a0_out, b_out, dev_out, alm_out, 8000, 0
    bz = math.log(q0 / (1.0 - q0))
    vi = q0 * (1.0 - q0)
    b0 = bz
    for i in range(no):
        v[i] = vi * w[i]
        r[i] = w[i] * (y[i] - q0)
        q[i] = q0
    xmz = vi
    dev1 = -(bz * q0 + math.log(1.0 - q0))
    dev0 = dev1
    for i in range(no):
        if y[i] > 0.0:
            dev0 += w[i] * y[i] * math.log(y[i])
        if y[i] < 1.0:
            dev0 += w[i] * (1.0 - y[i]) * math.log(1.0 - y[i])
    thr = thr * dev0
    ga = np.zeros(ni)
    for j in range(ni):
        if ju[j]:
            ga[j] = abs(_dot(r, XT[j]))
    ixx = np.zeros(ni, dtype=np.bool_)
    mm = np.zeros(ni, dtype=np.int64) # 0 = inactive, else activation rank
    ia = np.zeros(ni, dtype=np.int64)
    nin = 0
    nlp = 0

    lmda_curr = 0.0
    lmu = 0
    for m in range(nlam):
        alm0 = lmda_curr
        alm = alm0
        if flmin >= 1.0:
            alm = ulam[m]
        elif m > 1:
            alm = alm * alf
        elif m == 0:
            alm = big
        else:
            alm0 = 0.0
            for j in range(ni):
                if ju[j] == 0 or vp[j] <= 0.0:
                    continue
                alm0 = max(alm0, abs(ga[j]) / vp[j])
            alm0 /= max(beta, 1e-3)
            alm = alm0 * alf
        lmda_curr = alm
        dem = alm * omb
        ab = alm * beta
        prev_lmda = alm0

        # point fit: irls
        tlam = beta * (2.0 * alm - prev_lmda)
        for k in range(ni):
            if ixx[k] or not ju[k]:
                continue
            if ga[k] > tlam * vp[k]:
                ixx[k] = True
        while True:
            if nlp > maxit:
                return lmu, a0_out, b_out, dev_out, alm_out, -1, nlp
            bs0 = b0
            for l in range(nin):
                k = ia[l]
                bs[k] = b[k]
            for j in range(ni):
                if ixx[j]:
                    s = 0.0
                    xj = XT[j]
                    for i in range(no):
                        s += v[i] * xj[i] * xj[i]
                    xv[j] = s
            while True:
                # full pass over the strong set
                nlp += 1
                dlx = 0.0
                for k in range(ni):
                    if not ixx[k]:
                        continue
                    xk = XT[k]
                    old = b[k]
                    gk = _dot(r, xk)
                    u = gk + old * xv[k]
                    vv = abs(u) - vp[k] * ab
                    new = 0.0
                    if vv > 0.0:
                        new = math.copysign(vv, u) / (xv[k] + vp[k] * dem)
                    b[k] = new
                    if new == old:
                        continue
                    if mm[k] == 0:
                        nin += 1
                        mm[k] = nin
                        ia[nin - 1] = k
                    d = new - old
                    dlx = max(dlx, xv[k] * d * d)
                    for i in range(no):
                        r[i] -= d * v[i] * xk[i]
                rs = 0.0
                for i in range(no):
                    rs += r[i]
                d = rs / xmz
                if d != 0.0:
                    b0 += d
                    dlx = max(dlx, xmz * d * d)
                    for i in range(no):
                        r[i] -= d * v[i]
                if dlx < thr:
                    break
                if nlp > maxit:
                    return lmu, a0_out, b_out, dev_out, alm_out, -1, nlp
                # partial passes over the active set
                while True:
                    nlp += 1
                    dlx = 0.0
                    for l in range(nin):
                        k = ia[l]
                        xk = XT[k]
                        old = b[k]
                        gk = _dot(r, xk)
                        u = gk + old * xv[k]
                        vv = abs(u) - vp[k] * ab
                        new = 0.0
                        if vv > 0.0:
                            new = math.copysign(vv, u) / (xv[k] + vp[k] * dem)
                        b[k] = new
                        if new == old:
                            continue
                        d = new - old
                        dlx = max(dlx, xv[k] * d * d)
                        for i in range(no):
                            r[i] -= d * v[i] * xk[i]
                    rs = 0.0
                    for i in range(no):
                        rs += r[i]
                    d = rs / xmz
                    if d != 0.0:
                        b0 += d
                        dlx = max(dlx, xmz * d * d)
                        for i in range(no):
                            r[i] -= d * v[i]
                    if dlx < thr:
                        break
                    if nlp > maxit:
                        return lmu, a0_out, b_out, dev_out, alm_out, -1, nlp
            for i in range(no):
                fi = b0
                for l in range(nin):
                    k = ia[l]
                    fi += b[k] * XT[k, i]
                if fi < fmin:
                    q[i] = 0.0
                elif fi > fmax:
                    q[i] = 1.0
                else:
                    q[i] = 1.0 / (1.0 + math.exp(-fi))
            s = 0.0
            for i in range(no):
                v[i] = w[i] * q[i] * (1.0 - q[i])
                s += v[i]
            xmz = s
            if xmz <= vmin:
                break
            for i in range(no):
                r[i] = w[i] * (y[i] - q[i])
            # strong-set / convergence check
            diff0 = b0 - bs0
            ix = xmz * diff0 * diff0 > thr
            if not ix:
                for l in range(nin):
                    k = ia[l]
                    dk = b[k] - bs[k]
                    if xv[k] * dk * dk > thr:
                        ix = True
                        break
            if not ix:
                for k in range(ni):
                    if ixx[k] or not ju[k]:
                        continue
                    ga[k] = abs(_dot(r, XT[k]))
                kkt_passed = True
                for k in range(ni):
                    if ixx[k] or not ju[k]:
                        continue
                    if ga[k] > ab * vp[k]:
                        ixx[k] = True
                        kkt_passed = False
                if kkt_passed:
                    break
        for l in range(nin):
            k = ia[l]
            b_out[k, m] = b[k]
        a0_out[m] = b0
        devi = 0.0
        pmax = 1.0 - pmin
        for i in range(no):
            pi = min(max(pmin, q[i]), pmax)
            devi -= w[i] * (y[i] * math.log(pi) + (1.0 - y[i]) * math.log(1.0 - pi))
        dev_out[m] = (dev1 - devi) / dev0
        alm_out[m] = alm
        me = 0
        for l in range(nin):
            if b[ia[l]] != 0.0:
                me += 1
        prev_dev = 0.0 if m == 0 else dev_out[m - 1]
        lmu = m + 1
        if lmu < mnl or flmin >= 1.0:
            continue
        if me > ni + 1 or (dev_out[m] - prev_dev) < fdev or dev_out[m] > devmax:
            break
        if xmz <= vmin:
            break
    return lmu, a0_out, b_out, dev_out, alm_out, jerr, nlp
