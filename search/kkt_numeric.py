"""Numerical (80-digit, not rigorous) check of the optimality conditions at the record point:
multipliers of the 145 zero entries, and the second-order condition along the solution curve."""
import os

import mpmath as mp
import numpy as np

import polish
import slp
import ssp

mp.mp.dps = 80
here = os.path.dirname(os.path.abspath(__file__))
inp = os.environ.get("PC90013_PROPOSER", os.path.join(here, "..", "proposer"))
A, b = ssp.load_tableau(os.path.join(inp, "submission", "example_submission.json"))
r0 = 11.0
x0, ok = slp.restore(np.maximum(slp.pack(ssp.P_from_butcher(A, b, r0)), 0), r0)
xf, rf, it = slp.climb(x0, r0)
x, r, F = polish.polish(xf, rf, log=lambda s: None)
NP, NV = ssp.NP, slp.NV
row_of = [int(ssp.IL[0][k]) - 1 if k < NP else k - NP for k in range(NV)]

g, Jp, gr, K = polish.resid_jac_mp(polish.unpack_mp(x), r)
print("max |g| =", mp.nstr(max(abs(v) for v in g), 5), " r =", mp.nstr(r, 40))


def dcol(k):                       # d g / d x_k (zero for slacks)
    return [Jp[m, k] if k < NP else mp.mpf(0) for m in range(8)]


# KKT: sum_m lam_m dg_m/dx_j - nu_row(j) = 0 for positive j;  1 + lam.gr = 0
M = mp.zeros(26, 25)
rhs = mp.zeros(26, 1)
for e, k in enumerate(F):
    d = dcol(k)
    for m in range(8):
        M[e, m] = d[m]
    M[e, 8 + row_of[k]] = -1
for m in range(8):
    M[25, m] = gr[m]
rhs[25] = -1
sol = mp.lu_solve(M.T * M, M.T * rhs)
res = M * sol - rhs
print("KKT least-squares residual:", mp.nstr(max(abs(v) for v in res), 5))
lam = [sol[m] for m in range(8)]
nu = [sol[8 + i] for i in range(17)]
print("lambda =", [mp.nstr(v, 12) for v in lam])
print("nu     =", [mp.nstr(v, 8) for v in nu])
Fset = set(F)
mus = []
for k in range(NV):
    if k in Fset:
        continue
    d = dcol(k)
    mus.append((nu[row_of[k]] - sum(lam[m] * d[m] for m in range(8)), k))
mus.sort()
print("zero entries:", len(mus), " smallest multipliers:", [(mp.nstr(v, 8), k) for v, k in mus[:6]])
print("largest:", mp.nstr(mus[-1][0], 8))

# tangent of the solution curve inside the pattern: null vector of the 25 x 25 matrix
Hm = mp.zeros(25, 25)
for c, k in enumerate(F):
    d = dcol(k)
    for m in range(8):
        Hm[m, c] = d[m]
    Hm[8 + row_of[k], c] = 1
U, S, V = mp.svd_r(Hm)
print("two smallest singular values:", mp.nstr(S[24], 5), mp.nstr(S[23], 5))
t = [V[24, c] for c in range(25)]
h = mp.mpf(10) ** -25


def g_at(s):
    xs = x.copy()
    for c, k in enumerate(F):
        xs[k] = x[k] + s * t[c]
    return polish.resid_jac_mp(polish.unpack_mp(xs), r)[0]


gp, gm = g_at(h), g_at(-h)
d2 = [(gp[m] - 2 * g[m] + gm[m]) / h ** 2 for m in range(8)]
q = sum(lam[m] * d2[m] for m in range(8))
print("second-order term  lambda . d2g/ds2 =", mp.nstr(q, 12), " (negative = strict local maximum)")
