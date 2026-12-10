"""High-precision polish and export of a canonical-form end point.

Takes a record of slp.py (x, r), keeps its sparsity pattern, and runs a least-norm Newton iteration in
80-digit arithmetic on the 8 order conditions and the 17 row sums in the unknowns (positive entries, r).
If the pattern has 25 positive entries the solutions form a curve; r is then maximised along the curve
(fold point) by a secant iteration on the r-component of the tangent.  Writes the Butcher tableau with
60 significant digits.

Usage: python polish.py <runs.jsonl> <seed | best> <out_submission.json>
"""
import json
import sys

import mpmath as mp
import numpy as np

import slp
import ssp

mp.mp.dps = 80
N = ssp.N
NP = ssp.NP
IL = ssp.IL
ZERO, ONE = mp.mpf(0), mp.mpf(1)
POW = [1, 2, 3, 3, 4, 4, 4, 4]
TARGET = [ONE, ONE / 2, ONE / 3, ONE / 6, ONE / 4, ONE / 8, ONE / 12, ONE / 24]


def omat(n, m):
    a = np.empty((n, m), dtype=object)
    a[:] = ZERO
    return a


def inv_unit_lower(P):
    """(I - P)^{-1} for strictly lower triangular P, by forward substitution."""
    Nm = omat(N, N)
    for i in range(N):
        Nm[i, i] = ONE
        for j in range(i):
            if P[i, j] != 0:
                Nm[i, :j + 1] = Nm[i, :j + 1] + P[i, j] * Nm[j, :j + 1]
    return Nm


def resid_jac_mp(P, r):
    Nm = inv_unit_lower(P)
    K = Nm.copy()
    for i in range(N):
        K[i, i] = ZERO
    e = np.array([ONE] * N, dtype=object)
    a = np.array([ZERO] * N, dtype=object)
    a[N - 1] = ONE
    kap = K.dot(e)
    beta = K[N - 1].copy()
    k2 = kap * kap
    k3 = k2 * kap
    Kk = K.dot(kap)
    Kk2 = K.dot(k2)
    KKk = K.dot(Kk)
    rho = [kap[N - 1], Kk[N - 1], Kk2[N - 1], KKk[N - 1], beta.dot(k3), beta.dot(kap * Kk),
           K.dot(Kk2)[N - 1], K.dot(KKk)[N - 1]]
    rp = [r ** p for p in POW]
    g = [rho[m] / rp[m] - TARGET[m] for m in range(8)]
    Tb = beta.dot(K)
    TTb = Tb.dot(K)
    terms = [
        [(a, e)],
        [(a, kap), (beta, e)],
        [(a, k2), (2 * beta * kap, e)],
        [(a, Kk), (beta, kap), (Tb, e)],
        [(a, k3), (3 * beta * k2, e)],
        [(a, kap * Kk), (beta * Kk, e), (beta * kap, kap), ((beta * kap).dot(K), e)],
        [(a, Kk2), (beta, k2), (2 * Tb * kap, e)],
        [(a, KKk), (beta, Kk), (Tb, kap), (TTb, e)],
    ]
    NT = Nm.T
    Jp = omat(8, NP)
    for m, tl in enumerate(terms):
        U = omat(N, N)
        for (u, w) in tl:
            U = U + np.outer(NT.dot(u), Nm.dot(w))
        Jp[m] = U[IL] / rp[m]
    gr = [-POW[m] * rho[m] / (rp[m] * r) for m in range(8)]
    return g, Jp, gr, K


def unpack_mp(x):
    P = omat(N, N)
    P[IL] = x[:NP]
    return P


def system(x, r, F):
    """h (25) and its Jacobian (25 x (nF + 1)) in the unknowns (x[F], r)."""
    g, Jp, gr, _K = resid_jac_mp(unpack_mp(x), r)
    nF = len(F)
    H = mp.zeros(25, nF + 1)
    for c, k in enumerate(F):
        if k < NP:
            for m in range(8):
                H[m, c] = Jp[m, k]
            H[8 + IL[0][k] - 1, c] = ONE
        else:
            H[8 + (k - NP), c] = ONE
    for m in range(8):
        H[m, nF] = gr[m]
    h = mp.zeros(25, 1)
    for m in range(8):
        h[m] = g[m]
    rows = [ZERO] * 17
    for k in F:
        i = IL[0][k] - 1 if k < NP else k - NP
        rows[i] += x[k]
    for i in range(17):
        h[8 + i] = rows[i] - ONE
    return h, H


def newton(x, r, F, extra=None, tol=mp.mpf(10) ** -70, maxit=30):
    """Least-norm Newton on h = 0; extra = (t0, z0, s) adds the arclength equation t0.(z - z0) = s."""
    nF = len(F)
    for _ in range(maxit):
        h, H = system(x, r, F)
        if extra is not None:
            t0, z0, s = extra
            z = mp.matrix([x[k] for k in F] + [r])
            H2 = mp.zeros(26, nF + 1)
            H2[:25, :] = H
            for c in range(nF + 1):
                H2[25, c] = t0[c]
            h2 = mp.zeros(26, 1)
            h2[:25, 0] = h
            h2[25] = (t0.T * (z - z0))[0] - s
            H, h = H2, h2
        res = max(abs(v) for v in h)
        if res < tol:
            return x, r, res
        if H.rows == H.cols:
            d = mp.lu_solve(H, -h)
        else:
            d = H.T * mp.lu_solve(H * H.T, -h)
        for c, k in enumerate(F):
            x[k] = x[k] + d[c]
        r = r + d[nF]
    return x, r, res


def tangent(x, r, F):
    """Unit null vector of the 25 x 26 Jacobian (pattern with 25 positive entries), oriented by its largest x-part."""
    _h, H = system(x, r, F)
    n = H.cols
    # null vector via solving [H; e_j^T] t = e_last for the best-conditioned j
    best = None
    for j in range(n):
        M = mp.zeros(n, n)
        M[:25, :] = H
        M[25, j] = ONE
        rhs = mp.zeros(n, 1)
        rhs[25] = ONE
        try:
            t = mp.lu_solve(M, rhs)
        except ZeroDivisionError:
            continue
        nt = mp.norm(t)
        if best is None or nt < best[0]:
            best = (nt, t / nt)
    return best[1]


def polish(x_float, r_float, log=print):
    x = np.array([mp.mpf(float(v)) if v > 1e-9 else ZERO for v in x_float], dtype=object)
    F = [k for k in range(len(x)) if x[k] != 0]
    r = mp.mpf(float(r_float))
    log(f"pattern: {len(F)} positive entries")
    x, r, res = newton(x, r, F)
    log(f"least-norm Newton: residual {mp.nstr(res, 3)}, r = {mp.nstr(r, 30)}")
    if len(F) == 25:
        # maximise r along the solution curve: secant on the r-component of the tangent
        nF = 25
        t0 = tangent(x, r, F)
        z0 = mp.matrix([x[k] for k in F] + [r])

        def at(s):
            xs = x.copy()
            for c, k in enumerate(F):
                xs[k] = z0[c] + s * t0[c]
            rs = z0[nF] + s * t0[nF]
            xs, rs, _ = newton(xs, rs, F, extra=(t0, z0, s))
            t = tangent(xs, rs, F)
            if (t.T * t0)[0] < 0:
                t = -t
            return xs, rs, t[nF]

        s_a, (xa, ra, fa) = mp.mpf(0), at(mp.mpf(0))
        s_b = mp.mpf("1e-7") * (1 if fa > 0 else -1)
        xb, rb, fb = at(s_b)
        for itn in range(40):
            if fb == fa or abs(fb) < mp.mpf(10) ** -60:
                break
            s_c = s_b - fb * (s_b - s_a) / (fb - fa)
            s_a, fa = s_b, fb
            s_b = s_c
            xb, rb, fb = at(s_b)
            log(f"  fold secant {itn}: s = {mp.nstr(s_b, 5)}, dr/ds = {mp.nstr(fb, 5)}, r = {mp.nstr(rb, 30)}")
        x, r = xb, rb
    mn = min(x[k] for k in F)
    log(f"final r = {mp.nstr(r, 40)}; smallest positive entry {mp.nstr(mn, 5)}")
    return x, r, F


def export(x, r, path, digits=60):
    _g, _Jp, _gr, K = resid_jac_mp(unpack_mp(x), r)
    A = [[("0" if K[i, j] == 0 else mp.nstr(K[i, j] / r, digits, strip_zeros=False)) for j in range(17)] for i in range(17)]
    b = [("0" if K[17, j] == 0 else mp.nstr(K[17, j] / r, digits, strip_zeros=False)) for j in range(17)]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"A": A, "b": b}, fh, indent=1)


if __name__ == "__main__":
    runs, which, out = sys.argv[1], sys.argv[2], sys.argv[3]
    recs = [json.loads(l) for l in open(runs, encoding="utf-8") if l.strip()]
    recs = [q for q in recs if q.get("ok")]
    rec = max(recs, key=lambda q: q["r"]) if which == "best" else next(q for q in recs if q["seed"] == int(which))
    print("seed", rec["seed"], "float r", rec["r"])
    x, r, F = polish(np.array(rec["x"]), rec["r"])
    export(x, r, out)
    print("written", out)
