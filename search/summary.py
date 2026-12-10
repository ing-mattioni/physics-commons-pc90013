"""Distribution of end points in one or more multistart files.  Usage: python summary.py <runs.jsonl> [...]"""
import collections
import json
import sys

recs = []
for f in sys.argv[1:]:
    recs += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
ok = [q for q in recs if q.get("ok")]
print(len(recs), "starts,", len(ok), "feasible;", "mean sec", round(sum(q.get("sec", 0) for q in recs) / max(1, len(recs)), 2))
cnt = collections.Counter(round(q["r"], 5) for q in ok)
top = sorted(cnt.items(), reverse=True)[:25]
for r, n in top:
    sigs = collections.Counter(q["sig"] for q in ok if round(q["r"], 5) == r)
    nn = sorted(set(q["nnz"] for q in ok if round(q["r"], 5) == r))
    print(f"  r = {r:.5f}  x{n:4d}  patterns {len(sigs):3d}  nnz {nn}")
print("fraction above 11.2:", sum(1 for q in ok if q["r"] > 11.2) / max(1, len(ok)))
