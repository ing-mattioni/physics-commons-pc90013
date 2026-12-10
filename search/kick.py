"""Constrained detours ("kicks") around a known end point.

Two kinds of detour from an end point (x*, r*) with positive set S:
  force  q, t : for q not in S, impose x_q >= t, find a method at a lower radius, climb under that
                constraint, then release it and climb freely;
  remove p    : for p in S, forbid x_p, find a method at a lower radius without it, climb, release, climb.
Every final value is the radius of a valid method; anything above the base value is a different, better basin.

Usage: python kick.py <runs.jsonl> <rank> <out.jsonl> [procs]     (rank 0 = best distinct end point)
"""
import json
import sys
import time

import numpy as np

import slp
import ssp

NP, NV = ssp.NP, slp.NV
ROW = np.concatenate([ssp.IL[0] - 1, np.arange(ssp.S)])      # simplex row (0..S-1) of every variable
BASE = {}
DROPS = (0.3, 1.0, 2.5)


def renorm(x, rows):
    for row in rows:
        m = ROW == row
        s = x[m].sum()
        if s < 1e-9:
            x[NP + row] = 1.0                           # empty row: restart from u
        else:
            x[m] /= s
    return x


def task(args):
    kind, k, t = args
    x0, r0 = BASE["x"], BASE["r"]
    t0 = time.time()
    x = x0.copy()
    allowed, xmin = None, None
    if kind == "force":
        m = ROW == ROW[k]
        x[m] *= (1.0 - t)
        x[k] = t
        xmin = np.zeros(NV)
        xmin[k] = t
    else:
        x[k] = 0.0
        renorm(x, [ROW[k]])
        allowed = np.ones(NV, bool)
        allowed[k] = False
    ok = False
    for dr in DROPS:
        xs, ok = slp.phase1(x, r0 - dr, allowed=allowed, xmin=xmin)
        if ok:
            break
    if not ok:
        return {"kind": kind, "k": int(k), "t": t, "ok": False}
    xs, r1, it1 = slp.climb(xs, r0 - dr, allowed=allowed, xmin=xmin)
    xs, r2, it2 = slp.climb(xs, r1)
    return {"kind": kind, "k": int(k), "t": t, "ok": True, "r_detour": r1, "r": r2, "nnz": int((xs > 1e-9).sum()),
            "sig": slp.signature(xs), "x": [float(v) for v in xs], "sec": round(time.time() - t0, 2)}


def init(x, r):
    BASE["x"], BASE["r"] = x, r


def distinct_end_points(path):
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    ok = sorted([c for c in recs if c.get("ok")], key=lambda c: -c["r"])
    out, seen = [], set()
    for c in ok:
        if round(c["r"], 5) not in seen:
            seen.add(round(c["r"], 5))
            out.append(c)
    return out


if __name__ == "__main__":
    import multiprocessing as mp

    runs, rank, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    procs = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    base = distinct_end_points(runs)[rank]
    x, r = np.array(base["x"]), base["r"]
    x[x < 1e-9] = 0.0
    S = np.flatnonzero(x > 0)
    Q = np.flatnonzero(x == 0)
    tasks = [("force", q, t) for q in Q for t in (0.03, 0.15, 0.4)] + [("remove", p, 0.0) for p in S]
    print(f"base r = {r:.8f}, {len(S)} positive entries, {len(tasks)} detours", flush=True)
    t0 = time.time()
    best = r
    vals = {}
    with mp.Pool(procs, initializer=init, initargs=(x, r)) as pool, open(out, "a", encoding="utf-8") as fh:
        for n, res in enumerate(pool.imap_unordered(task, tasks, chunksize=4)):
            res["base_r"] = r
            fh.write(json.dumps(res) + "\n")
            if res["ok"]:
                key = round(res["r"], 5)
                vals[key] = vals.get(key, 0) + 1
                if res["r"] > best + 1e-7:
                    best = res["r"]
                    print(f"[{time.time() - t0:6.0f}s] detour {n + 1}/{len(tasks)} ({res['kind']} {res['k']} {res['t']}): "
                          f"r = {best:.10f}", flush=True)
    top = sorted(vals.items(), reverse=True)[:12]
    print(f"done in {time.time() - t0:.0f} s; best {best:.10f}; end points: {top}")
