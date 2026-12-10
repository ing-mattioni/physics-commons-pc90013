"""Smoke tests of slp.py: climb from the record point and from a few random starts, with timings."""
import os
import time

import numpy as np

import slp
import ssp

here = os.path.dirname(os.path.abspath(__file__))
rec = os.path.join(os.environ.get("PC90013_PROPOSER", os.path.join(here, "..", "proposer")), "submission", "example_submission.json")
A, b = ssp.load_tableau(rec)

# 1. start below the record on the record's own tableau (admissible at any smaller r)
r0 = 10.5
x0 = slp.pack(ssp.P_from_butcher(A, b, r0))
x0, ok = slp.restore(np.maximum(x0, 0), r0)
t = time.time()
x, r, it = slp.climb(x0, r0, verbose=True)
print("from record tableau at r0=10.5:", ok, "-> r =", repr(r), "it", it, "nnz", (x > 1e-9).sum(), round(time.time() - t, 2), "s")

# 2. random starts
for seed in range(6):
    t = time.time()
    out = slp.one_start(seed)
    print(seed, out["ok"], out.get("r"), out.get("it"), out.get("nnz"), out["sec"])
