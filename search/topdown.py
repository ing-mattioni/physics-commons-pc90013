"""Top-down homotopy: start from the linear-optimal skeleton (r = 12, fails the nonlinear order conditions)
and lower r step by step, minimising the l1 order residual at each r from the previous point, until a
method exists; then climb.  Usage: python topdown.py [restart_row] [step]"""
import sys

import numpy as np

import slp
import ssp


def min_l1(x, r, maxit=200):
    """Trust-region SLP on the l1 order residual at fixed r; returns the last iterate and its residual."""
    from slp import NV, NP, E, S, NEQ, _lp
    delta = 0.1
    g, Jp, _ = ssp.resid_jac(slp.unpack(x), r)
    f = np.abs(g).sum()
    for _ in range(maxit):
        if f < 1e-9:
            break
        c = np.concatenate([np.zeros(NV), np.ones(16)])
        A_eq = np.zeros((NEQ, NV + 16))
        A_eq[:8, :NP] = Jp
        A_eq[:8, NV:NV + 8] = -np.eye(8)
        A_eq[:8, NV + 8:] = np.eye(8)
        A_eq[8:, :NV] = E
        b_eq = np.concatenate([-g, np.zeros(S)])
        lo = np.concatenate([-np.minimum(x, delta), np.zeros(16)])
        hi = np.concatenate([np.full(NV, delta), np.full(16, np.inf)])
        res = _lp(c, A_eq, b_eq, lo, hi)
        if res.status != 0:
            delta *= 0.5
            if delta < 1e-10:
                break
            continue
        pred = f - res.fun
        if pred <= 1e-15:
            break
        xn = np.maximum(x + res.x[:NV], 0.0)
        gn, Jn, _ = ssp.resid_jac(slp.unpack(xn), r)
        fn = np.abs(gn).sum()
        if f - fn >= 0.1 * pred:
            x, g, Jp, f = xn, gn, Jn, fn
            delta = min(delta * 2.0, 0.3)
        else:
            delta *= 0.5
            if delta < 1e-10:
                break
    return x, f


def skeleton(restart_row, alpha, v_final):
    """Chain; stage `restart_row` (1-based stage index) = alpha u + (1 - alpha) E(previous); final keeps v_final on u."""
    P = np.zeros((ssp.N, ssp.N))
    for i in range(1, ssp.N):
        P[i, i - 1] = 1.0
    i = restart_row - 1
    P[i, i - 1] = 1.0 - alpha
    P[ssp.N - 1, ssp.N - 2] = 1.0 - v_final
    return slp.pack(P)


if __name__ == "__main__":
    row = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    step = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
    x = skeleton(row, 24 / 35 * 85 / 84, 1 / 85)
    g = ssp.resid_jac(slp.unpack(x), 12.0, False)[0]
    print("skeleton residuals at r = 12:", np.round(g, 5))
    r = 12.0 - step
    while r > 10.5:
        x, f = min_l1(x, r)
        print(f"r = {r:.3f}: l1 residual {f:.3e}, nnz {(x > 1e-9).sum()}", flush=True)
        if f < 1e-8:
            xs, ok = slp.restore(x, r)
            if ok:
                xs, rr, it = slp.climb(xs, r)
                print("feasible; climb ->", repr(rr), "nnz", (xs > 1e-9).sum())
                break
        r -= step
