"""Last-40-step comparison of the half-filled U=8 optimiser variants (blocked errors)."""
import json, os
from math import sqrt
r = {}
for k in ("control", "shift", "big", "spin", "both"):
    f = f"runs/p6_{k}/log.jsonl"
    if not os.path.exists(f): continue
    Q = [json.loads(l) for l in open(f)]; q = Q[-40:]; e = [x["e"] for x in q]; b = [sum(e[i:i+8]) / 8 for i in range(0, 40, 8)]; m = sum(b) / 5; se = sqrt(sum((v - m) ** 2 for v in b) / 20)
    r[k] = (m, se); s2 = [x["S2"] for x in q if x.get("S2") is not None]; v = sorted(x["var"] for x in q)[20]
    print(f"{k:8s} steps={len(Q)} E/N={m:.6f}({se:.6f}) var={v:.3f} S2={sum(s2)/len(s2) if s2 else float('nan'):.3f} dt={sorted(x['dt'] for x in Q)[len(Q)//2]:.2f}s vs control {(m-r['control'][0])*1e4:+.2f}({sqrt(se**2+r['control'][1]**2)*1e4:.2f})e-4")
