"""Doped C4v test: energy against wall time for every variant (training averages, blocked errors over the last quarter)."""
import json, os
from math import sqrt
for k in ("none", "M-", "M+", "A2", "B1"):
    f = f"runs/c4v_{k}/log.jsonl"
    if not os.path.exists(f): continue
    Q = [json.loads(l) for l in open(f)]; n = max(5, len(Q) // 4); q = Q[-n:]; e = [x["e"] for x in q]; w = max(1, n // 5); b = [sum(e[i*w:(i+1)*w]) / w for i in range(5)]; m = sum(b) / 5; se = sqrt(sum((v - m) ** 2 for v in b) / 20)
    print(f"{k:5s} steps={len(Q):4d} wall={(sum(x['dt'] for x in Q))/60:5.1f} min dt={sorted(x['dt'] for x in Q)[len(Q)//2]:.2f}s E/N(last {n})={m:.6f}({se:.6f}) var={sorted(x['var'] for x in q)[n//2]:.3f} acc={q[-1]['acc']:.2f}")
