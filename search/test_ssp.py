"""Checks of ssp.py: record tableau in canonical form, Jacobian against finite differences."""
import os
import sys

import numpy as np

import ssp

here = os.path.dirname(os.path.abspath(__file__))
rec = os.path.join(os.environ.get("PC90013_PROPOSER", os.path.join(here, "..", "proposer")), "submission", "example_submission.json")
A, b = ssp.load_tableau(rec)
r = 11.256873640807410
P = ssp.P_from_butcher(A, b, r)
g, Jp, gr = ssp.resid_jac(P, r)
print("record: max |g| =", np.abs(g).max())
print("min P entry =", P[ssp.IL].min(), " min slack =", (1 - P.sum(1)).min())
nz = (P[ssp.IL] > 1e-9).sum()
v = 1 - P.sum(1)
print("nonzero P entries:", nz, " nonzero slacks (rows 1..17):", (v[1:] > 1e-9).sum())
np.set_printoptions(linewidth=250, precision=4, suppress=True)
print(P)
print("slack", v)
print("float bisection C =", ssp.ssp_coeff_float(A, b))

# finite differences
rng = np.random.default_rng(0)
P0 = np.zeros((18, 18))
P0[ssp.IL] = rng.random(ssp.NP) * 0.1
r0 = 7.3
g0, J0, gr0 = ssp.resid_jac(P0, r0)
h = 1e-6
err = 0.0
for k in range(ssp.NP):
    Pp = P0.copy(); Pm = P0.copy()
    Pp[ssp.IL[0][k], ssp.IL[1][k]] += h
    Pm[ssp.IL[0][k], ssp.IL[1][k]] -= h
    fd = (ssp.resid_jac(Pp, r0, False)[0] - ssp.resid_jac(Pm, r0, False)[0]) / (2 * h)
    err = max(err, np.abs(fd - J0[:, k]).max() / (1 + np.abs(J0[:, k]).max()))
fdr = (ssp.resid_jac(P0, r0 + h, False)[0] - ssp.resid_jac(P0, r0 - h, False)[0]) / (2 * h)
print("max rel FD error dP:", err, " dr:", np.abs(fdr - gr0).max())
