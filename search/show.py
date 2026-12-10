"""Print the canonical structure of the best distinct end points.  Usage: python show.py <runs.jsonl> [n]"""
import json
import sys

import numpy as np

import slp
import ssp

recs = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
ok = sorted([q for q in recs if q.get("ok")], key=lambda q: -q["r"])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
seen = set()
for q in ok:
    key = round(q["r"], 5)
    if key in seen:
        continue
    seen.add(key)
    if len(seen) > n:
        break
    x = np.array(q["x"])
    P = slp.unpack(x)
    v = x[ssp.NP:]
    print(f"--- r = {q['r']:.8f}  nnz {q['nnz']}  seed {q['seed']}")
    for i in range(1, ssp.N):
        ent = [(j, P[i, j]) for j in range(i) if P[i, j] > 1e-9]
        if len(ent) == 1 and ent[0][0] == i - 1 and v[i - 1] < 1e-9:
            continue                          # plain Euler step from the previous stage
        s = " + ".join(f"{w:.4f} E(y{j + 1})" for j, w in ent)
        if v[i - 1] > 1e-9:
            s = f"{v[i - 1]:.4f} u + " + s
        name = f"y{i + 1}" if i < ssp.N - 1 else "u_new"
        print(f"   {name:6s} = {s}")
