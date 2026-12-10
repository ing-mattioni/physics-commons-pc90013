"""Write the approximate maximiser used as centre by verify.py, and its 60-digit Butcher tableau.

Climbs from the proposer's tableau (float search), polishes in 80-digit arithmetic at the maximum of r along
the solution curve, and writes
    <out_dir>/start_point.json      positive entries of [P, v] and r (75 digits; stage numbers 1..18, 18 = u_new)
    <out_dir>/exact_maximiser.json  Butcher tableau {"A": ..., "b": ...} with 60 significant digits

Usage: python make_start_point.py <example_submission.json of the proposer> <out_dir>
"""
import json
import os
import sys

import mpmath as mp
import numpy as np

import polish
import slp
import ssp

bench, out_dir = sys.argv[1], sys.argv[2]
A, b = ssp.load_tableau(bench)
r0 = 11.0
x0, _ = slp.restore(np.maximum(slp.pack(ssp.P_from_butcher(A, b, r0)), 0), r0)
xf, rf, _ = slp.climb(x0, r0)
x, r, F = polish.polish(xf, rf)
P, slack = [], []
for k in F:
    if k < ssp.NP:
        P.append([int(ssp.IL[0][k]) + 1, int(ssp.IL[1][k]) + 1, mp.nstr(x[k], 75)])
    else:
        slack.append([k - ssp.NP + 2, mp.nstr(x[k], 75)])
os.makedirs(out_dir, exist_ok=True)
json.dump({"comment": "approximate strict local maximiser of the SSP coefficient, canonical form; "
                      "P entry [i, j, value]: stage y_i uses E(y_j) with weight value (i = 18 is u_new); "
                      "slack [i, value]: weight of u in stage y_i",
           "stages": 17, "r": mp.nstr(r, 75), "P": P, "slack": slack},
          open(os.path.join(out_dir, "start_point.json"), "w", encoding="utf-8"), indent=1)
polish.export(x, r, os.path.join(out_dir, "exact_maximiser.json"))
print("written", out_dir)
