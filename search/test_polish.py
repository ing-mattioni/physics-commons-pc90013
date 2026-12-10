"""End-to-end test: climb from the record tableau, polish, export, run the official checker."""
import json
import os
import subprocess
import sys

import numpy as np

import polish
import slp
import ssp

here = os.path.dirname(os.path.abspath(__file__))
inp = os.environ.get("PC90013_PROPOSER", os.path.join(here, "..", "proposer"))
A, b = ssp.load_tableau(os.path.join(inp, "submission", "example_submission.json"))
r0 = 11.0
x0, ok = slp.restore(np.maximum(slp.pack(ssp.P_from_butcher(A, b, r0)), 0), r0)
x, r, it = slp.climb(x0, r0)
print("float climb:", repr(r), it)
xm, rm, F = polish.polish(x, r)
out = os.path.join(here, "test_record_repro.json")
polish.export(xm, rm, out)
print(subprocess.run([sys.executable, "-I", os.path.join(inp, "check.py"), out], capture_output=True, text=True).stdout)
