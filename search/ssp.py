"""Core algebra for SSPRK(17,4) in canonical (Shu-Osher) form.

B = [[A, 0], [b^T, 0]] is the 18x18 augmented Butcher matrix.  For a radius r,
    P = r B (I + r B)^{-1}      <=>      r B = K = P (I - P)^{-1}.
The method is admissible at r (C(A,b) >= r) iff P >= 0 and v = 1 - P 1 >= 0.
The 8 order-4 conditions are polynomial in K and r (see resid_jac).
"""
import json
import os

import numpy as np
from numba import njit

S = int(os.environ.get("SSP_STAGES", "17"))   # number of stages (17 for the problem; others for validation)
N = S + 1
IL = np.tril_indices(N, -1)          # strictly lower entries, row-major: (1,0),(2,0),(2,1),...
NP = IL[0].size                       # 153
TARGET = np.array([1.0, 1 / 2, 1 / 3, 1 / 6, 1 / 4, 1 / 8, 1 / 12, 1 / 24])
POW = np.array([1, 2, 3, 3, 4, 4, 4, 4])
EYE = np.eye(N)


def resid_jac_np(P, r, want_jac=True):
    """Reference implementation in plain NumPy (used to test the compiled one)."""
    Nm = np.linalg.inv(EYE - P)
    K = Nm - EYE
    kap = K.sum(1)
    beta = K[N - 1].copy()
    k2 = kap * kap
    k3 = k2 * kap
    Kk = K @ kap
    Kk2 = K @ k2
    KKk = K @ Kk
    rho = np.array([
        kap[N - 1],
        Kk[N - 1],
        Kk2[N - 1],
        KKk[N - 1],
        beta @ k3,
        beta @ (kap * Kk),
        (K @ Kk2)[N - 1],
        (K @ KKk)[N - 1],
    ])
    rp = r ** POW
    g = rho / rp - TARGET
    if not want_jac:
        return g, None, None
    a = np.zeros(N)
    a[N - 1] = 1.0
    e = np.ones(N)
    Tb = beta @ K            # K^T beta
    TTb = Tb @ K             # K^T K^T beta
    terms = [
        [(a, e)],
        [(a, kap), (beta, e)],
        [(a, k2), (2 * beta * kap, e)],
        [(a, Kk), (beta, kap), (Tb, e)],
        [(a, k3), (3 * beta * k2, e)],
        [(a, kap * Kk), (beta * Kk, e), (beta * kap, kap), ((beta * kap) @ K, e)],
        [(a, Kk2), (beta, k2), (2 * Tb * kap, e)],
        [(a, KKk), (beta, Kk), (Tb, kap), (TTb, e)],
    ]
    Jp = np.empty((8, NP))
    NT = Nm.T
    for m, tl in enumerate(terms):
        U = np.zeros((N, N))
        for (u, w) in tl:
            U += np.outer(NT @ u, Nm @ w)
        Jp[m] = U[IL] / rp[m]
    gr = -POW * rho / (rp * r)
    return g, Jp, gr


_TERM_M = np.array([0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5, 5, 6, 6, 6, 7, 7, 7, 7])
_IL0 = IL[0].astype(np.int64)
_IL1 = IL[1].astype(np.int64)
_POWF = POW.astype(np.float64)


@njit(cache=True)
def _resid_jac_nb(P, r, n, il0, il1, term_m, target, powf, want_jac):
    Nm = np.zeros((n, n))
    for i in range(n):
        Nm[i, i] = 1.0
        for j in range(i):
            pij = P[i, j]
            if pij != 0.0:
                for k in range(j + 1):
                    Nm[i, k] += pij * Nm[j, k]
    K = Nm.copy()
    for i in range(n):
        K[i, i] = 0.0
    kap = np.zeros(n)
    for i in range(n):
        for j in range(i):
            kap[i] += K[i, j]
    beta = K[n - 1].copy()
    k2 = kap * kap
    k3 = k2 * kap
    Kk = K @ kap
    Kk2 = K @ k2
    KKk = K @ Kk
    rho = np.empty(8)
    rho[0] = kap[n - 1]
    rho[1] = Kk[n - 1]
    rho[2] = Kk2[n - 1]
    rho[3] = KKk[n - 1]
    rho[4] = beta @ k3
    rho[5] = beta @ (kap * Kk)
    rho[6] = (K @ Kk2)[n - 1]
    rho[7] = (K @ KKk)[n - 1]
    rp = r ** powf
    g = rho / rp - target
    npar = il0.size
    Jp = np.zeros((8, npar))
    gr = -powf * rho / (rp * r)
    if not want_jac:
        return g, Jp, gr
    a = np.zeros(n)
    a[n - 1] = 1.0
    e = np.ones(n)
    Tb = beta @ K
    TTb = Tb @ K
    bk = beta * kap
    U = np.empty((21, n))
    W = np.empty((21, n))
    U[0] = a; W[0] = e
    U[1] = a; W[1] = kap
    U[2] = beta; W[2] = e
    U[3] = a; W[3] = k2
    U[4] = 2 * bk; W[4] = e
    U[5] = a; W[5] = Kk
    U[6] = beta; W[6] = kap
    U[7] = Tb; W[7] = e
    U[8] = a; W[8] = k3
    U[9] = 3 * beta * k2; W[9] = e
    U[10] = a; W[10] = kap * Kk
    U[11] = beta * Kk; W[11] = e
    U[12] = bk; W[12] = kap
    U[13] = bk @ K; W[13] = e
    U[14] = a; W[14] = Kk2
    U[15] = beta; W[15] = k2
    U[16] = 2 * Tb * kap; W[16] = e
    U[17] = a; W[17] = KKk
    U[18] = beta; W[18] = Kk
    U[19] = Tb; W[19] = kap
    U[20] = TTb; W[20] = e
    X = U @ Nm                      # rows: N^T u
    Y = W @ Nm.T                    # rows: N w
    for t in range(21):
        m = term_m[t]
        s = 1.0 / rp[m]
        for k in range(npar):
            Jp[m, k] += X[t, il0[k]] * Y[t, il1[k]] * s
    return g, Jp, gr


def resid_jac(P, r, want_jac=True):
    """Order residuals g (8,) in Butcher normalisation and their derivatives.

    Returns g, Jp (8, NP) = d g / d P[IL], gr (8,) = d g / d r.
    """
    g, Jp, gr = _resid_jac_nb(P, float(r), N, _IL0, _IL1, _TERM_M, TARGET, _POWF, want_jac)
    if not want_jac:
        return g, None, None
    return g, Jp, gr


def P_from_butcher(A, b, r):
    B = np.zeros((N, N))
    B[:S, :S] = A
    B[S, :S] = b
    return r * B @ np.linalg.inv(EYE + r * B)


def butcher_from_P(P, r):
    K = np.linalg.inv(EYE - P) - EYE
    B = K / r
    return B[:S, :S].copy(), B[S, :S].copy()


def load_tableau(path):
    d = json.load(open(path, encoding="utf-8"))
    A = np.array([[float(x) for x in row] for row in d["A"]])
    b = np.array([float(x) for x in d["b"]])
    return A, b


def ssp_coeff_float(A, b, tol=1e-11, hi=12.0):
    """Float bisection for the radius of absolute monotonicity (diagnostic only)."""
    def ok(r):
        P = P_from_butcher(A, b, r)
        return P[IL].min() >= -tol and (1 - P.sum(1)).min() >= -tol
    lo = 0.0
    if ok(hi):
        return hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo
