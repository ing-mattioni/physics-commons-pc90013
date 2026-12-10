"""Feasible-point sequential linear programming for SSPRK(17,4) in canonical form.

Variables: x = [P[IL] (153), v (17)] with every row of [P, v] on the unit simplex, and the radius r.
climb(): from a point with g(x, r) = 0, repeat { LP: max dr on the linearised order conditions inside a
box trust region; Newton restoration of g = 0 at the new r on the positive entries }.  r never decreases
and every accepted iterate is an order-4 method admissible at r (up to 1e-13), so r <= C(A, b).

Usage (multistart):  python slp.py <out.jsonl> <starts> <seed0> [procs] [base|small|high]
"""
import json
import sys
import time

import numpy as np
from scipy.optimize import linprog

import ssp

NP = ssp.NP
S = ssp.S
NEQ = 8 + S
NV = NP + S
E = np.zeros((S, NV))
for _k, (_i, _j) in enumerate(zip(*ssp.IL)):
    E[_i - 1, _k] = 1.0
for _i in range(S):
    E[_i, NP + _i] = 1.0


_ZEROS = np.zeros(NV)


def unpack(x):
    P = np.zeros((ssp.N, ssp.N))
    P[ssp.IL] = x[:NP]
    return P


def pack(P):
    x = np.empty(NV)
    x[:NP] = P[ssp.IL]
    x[NP:] = 1.0 - P.sum(1)[1:]
    return x


def restore(x, r, tol=1e-13, maxit=10, zero=1e-13, xmin=None):
    """Min-norm Newton on the entries above their floor (0 by default); fails if one would cross it."""
    x = x.copy()
    if xmin is None:
        xmin = _ZEROS
    low = x < xmin + zero
    x[low] = xmin[low]
    for _ in range(maxit):
        g, Jp, _gr = ssp.resid_jac(unpack(x), r)
        rowres = E @ x - 1.0
        if np.abs(g).max() < tol and np.abs(rowres).max() < 1e-14:
            return x, True
        F = x > xmin
        M = np.vstack([np.hstack([Jp, np.zeros((8, S))])[:, F], E[:, F]])
        rhs = np.concatenate([-g, -rowres])
        d, _res, _rank, _sv = np.linalg.lstsq(M, rhs, rcond=None)
        if np.abs(M @ d - rhs).max() > 1e-6 * (1 + np.abs(rhs).max()) and np.abs(M @ d - rhs).max() > 1e-12:
            return x, False
        xF = x[F] + d
        if (xF - xmin[F]).min() < -1e-12:
            return x, False
        x[F] = np.maximum(xF, xmin[F])
    g = ssp.resid_jac(unpack(x), r, False)[0]
    return x, bool(np.abs(g).max() < 10 * tol)


def _lp(c, A_eq, b_eq, lo, hi):
    return linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=np.column_stack([lo, hi]), method="highs")


def phase1(x, r, maxit=80, allowed=None, xmin=None):
    """Trust-region SLP on the l1 norm of the order residuals at fixed r."""
    delta = 0.2
    if xmin is None:
        xmin = _ZEROS
    g, Jp, _ = ssp.resid_jac(unpack(x), r)
    f = np.abs(g).sum()
    for _ in range(maxit):
        if f < 1e-7:
            return restore(x, r, xmin=xmin)
        # variables: d (NV), sp (8), sm (8)
        c = np.concatenate([np.zeros(NV), np.ones(16)])
        A_eq = np.zeros((NEQ, NV + 16))
        A_eq[:8, :NP] = Jp
        A_eq[:8, NV:NV + 8] = -np.eye(8)
        A_eq[:8, NV + 8:] = np.eye(8)
        A_eq[8:, :NV] = E
        b_eq = np.concatenate([-g, np.zeros(S)])
        lo = np.concatenate([-np.minimum(x - xmin, delta), np.zeros(16)])
        up = np.full(NV, delta) if allowed is None else np.where(allowed, delta, 0.0)
        hi = np.concatenate([up, np.full(16, np.inf)])
        res = _lp(c, A_eq, b_eq, lo, hi)
        if res.status != 0:
            delta *= 0.5
            if delta < 1e-8:
                return x, False
            continue
        pred = f - res.fun
        xn = np.maximum(x + res.x[:NV], xmin)
        gn, Jn, _ = ssp.resid_jac(unpack(xn), r)
        fn = np.abs(gn).sum()
        if pred <= 1e-14:
            return x, False
        if f - fn >= 0.1 * pred:
            x, g, Jp, f = xn, gn, Jn, fn
            delta = min(delta * 2.0, 0.5)
        else:
            delta *= 0.5
            if delta < 1e-8:
                return x, False
    return x, False


def climb(x, r, maxit=2000, delta0=0.1, delta_min=1e-9, verbose=False, allowed=None, xmin=None, delta_max=0.3):
    """Feasible SLP ascent in r.  Returns x, r, iterations."""
    delta = delta0
    it = 0
    if xmin is None:
        xmin = _ZEROS
    c = np.zeros(NV + 1)
    c[-1] = -1.0
    A_eq = np.zeros((NEQ, NV + 1))
    A_eq[8:, :NV] = E
    g, Jp, gr = ssp.resid_jac(unpack(x), r)
    while it < maxit and delta > delta_min:
        it += 1
        A_eq[:8, :NP] = Jp
        A_eq[:8, NV] = gr
        b_eq = np.concatenate([-g, np.zeros(S)])
        lo = np.concatenate([-np.minimum(x - xmin, delta), [0.0]])
        up = np.full(NV, delta) if allowed is None else np.where(allowed, delta, 0.0)
        hi = np.concatenate([up, [5.0 * delta]])
        res = _lp(c, A_eq, b_eq, lo, hi)
        if res.status != 0:
            delta *= 0.5
            continue
        dr = res.x[-1]
        if dr < 1e-13:
            break
        xn, ok = restore(np.maximum(x + res.x[:NV], xmin), r + dr, xmin=xmin)
        if ok:
            x, r = xn, r + dr
            g, Jp, gr = ssp.resid_jac(unpack(x), r)
            delta = min(delta * 1.5, delta_max)
        else:
            delta *= 0.5
        if verbose and it % 20 == 0:
            print(it, f"r={r:.10f} delta={delta:.2e} nnz={(x > 1e-12).sum()}")
    return x, r, it


def random_start(rng):
    """Rows on the simplex: a dominant Euler-chain entry plus a sparse random remainder."""
    P = np.zeros((ssp.N, ssp.N))
    kind = rng.integers(3)
    for i in range(1, ssp.N):
        w = np.zeros(i + 1)                      # columns 0..i-1 and the slack
        if kind == 0:                            # near chain, few extras
            m = rng.random(i + 1) < 2.0 / (i + 1)
            w[m] = rng.random(m.sum())
            w[i - 1] += rng.uniform(1.0, 6.0)
        elif kind == 1:                          # denser
            w = rng.dirichlet(np.full(i + 1, 0.3))
            w[i - 1] += rng.uniform(0.0, 2.0)
        else:                                    # chain with restarts from u or an earlier stage
            w[i - 1] = 1.0
            if rng.random() < 0.3:
                w[rng.integers(i + 1)] += rng.uniform(0.05, 1.0)
        w /= w.sum()
        P[i, :i] = w[:i]
    return pack(P)


def signature(x):
    return "".join("1" if t > 1e-9 else "0" for t in x)


VARIANT = {"name": "base"}


def set_variant(name):
    VARIANT["name"] = name


def one_start(seed):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    x0 = random_start(rng)
    var = VARIANT["name"]
    r0 = rng.uniform(0.60 * S, 0.655 * S) if var == "high" else rng.uniform(0.40 * S, 0.60 * S)
    x, ok = phase1(x0, r0)
    if not ok:
        return {"seed": int(seed), "ok": False, "r0": r0, "sec": round(time.time() - t0, 2)}
    if var == "small":
        x, r, it = climb(x, r0, delta0=0.01, delta_max=0.02, maxit=4000)
    else:
        x, r, it = climb(x, r0)
    return {"seed": int(seed), "ok": True, "r0": r0, "r": r, "it": it, "nnz": int((x > 1e-9).sum()),
            "sig": signature(x), "x": [float(t) for t in x], "sec": round(time.time() - t0, 2)}


if __name__ == "__main__":
    import multiprocessing as mp

    out, starts, seed0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    procs = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    variant = sys.argv[5] if len(sys.argv) > 5 else "base"      # base | small (short steps) | high (start at high r)
    best = 0.0
    t0 = time.time()
    with mp.Pool(procs, initializer=set_variant, initargs=(variant,)) as pool, open(out, "a", encoding="utf-8") as fh:
        for k, rec in enumerate(pool.imap_unordered(one_start, range(seed0, seed0 + starts), chunksize=4)):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if rec["ok"] and rec["r"] > best:
                best = rec["r"]
                print(f"[{time.time() - t0:7.0f}s] start {k + 1}/{starts} seed {rec['seed']}: best r = {best:.10f} "
                      f"(nnz {rec['nnz']}, {rec['it']} it)", flush=True)
    print("done", starts, "starts in", round(time.time() - t0), "s; best", best)
