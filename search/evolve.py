"""Recombination search: children take each stage (simplex row) from one of two known end points, with a
contiguous-block or row-wise crossover and an optional mutation; each child is made feasible at a lower
radius and climbed.  New distinct end points join the population.

Usage: python evolve.py <out.jsonl> <children> <seed> <procs> <runs.jsonl> [more runs ...]
"""
import json
import sys
import time

import numpy as np

import slp
import ssp
from kick import ROW

NP, NV, S = ssp.NP, slp.NV, ssp.S


def make_child(xa, xb, rng):
    x = xa.copy()
    mode = rng.integers(3)
    if mode == 0:                                    # block crossover
        k = rng.integers(1, S)
        rows = np.arange(S) >= k
    elif mode == 1:                                  # row-wise
        rows = rng.random(S) < 0.5
    else:                                            # a few rows from b
        rows = rng.random(S) < 3.0 / S
    m = rows[ROW]
    x[m] = xb[m]
    if rng.random() < 0.5:                           # mutation: one extra entry
        q = rng.integers(NV)
        t = rng.uniform(0.02, 0.4)
        mm = ROW == ROW[q]
        x[mm] *= (1 - t)
        x[q] += t
    return x


def task(args):
    xa, ra, xb, rb, seed = args
    rng = np.random.default_rng(seed)
    t0 = time.time()
    x = make_child(np.array(xa), np.array(xb), rng)
    ok = False
    for dr in (0.25, 0.8, 2.0):
        r0 = min(ra, rb) - dr
        xs, ok = slp.phase1(x, r0)
        if ok:
            break
    if not ok:
        return {"seed": int(seed), "ok": False}
    xs, r, it = slp.climb(xs, r0)
    return {"seed": int(seed), "ok": True, "r0": r0, "r": r, "it": it, "nnz": int((xs > 1e-9).sum()),
            "sig": slp.signature(xs), "x": [float(v) for v in xs], "sec": round(time.time() - t0, 2)}


if __name__ == "__main__":
    import multiprocessing as mp

    out, n_children, seed, procs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    pop = {}
    for f in sys.argv[5:]:
        for l in open(f, encoding="utf-8"):
            if l.strip():
                q = json.loads(l)
                if q.get("ok"):
                    key = round(q["r"], 5)
                    if key not in pop or q["r"] > pop[key]["r"]:
                        pop[key] = q
    rng = np.random.default_rng(seed)
    t0 = time.time()
    best = max(pop)
    print(f"population {len(pop)} distinct end points, best {best:.5f}", flush=True)
    done = new = 0
    with mp.Pool(procs) as pool, open(out, "a", encoding="utf-8") as fh:
        while done < n_children:
            keys = sorted(pop, reverse=True)[:40]
            w = np.exp(-np.arange(len(keys)) / 12.0)
            w /= w.sum()
            batch = []
            for _ in range(procs * 6):
                a, b = rng.choice(len(keys), 2, replace=False, p=w)
                qa, qb = pop[keys[a]], pop[keys[b]]
                batch.append((qa["x"], qa["r"], qb["x"], qb["r"], int(rng.integers(1 << 31))))
            for res in pool.imap_unordered(task, batch):
                done += 1
                fh.write(json.dumps(res) + "\n")
                if res["ok"]:
                    key = round(res["r"], 5)
                    if key not in pop:
                        pop[key] = res
                        new += 1
                        if key > 11.1:
                            print(f"[{time.time() - t0:6.0f}s] child {done}: new end point r = {res['r']:.8f} (nnz {res['nnz']})", flush=True)
                    if res["r"] > best + 1e-6:
                        best = res["r"]
                        print(f"[{time.time() - t0:6.0f}s] *** new best r = {best:.10f}", flush=True)
            fh.flush()
    print(f"done: {done} children in {time.time() - t0:.0f} s, {new} new end points, best {best:.10f}")
