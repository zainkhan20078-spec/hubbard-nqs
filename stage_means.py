import json,sys,numpy as np
d=sys.argv[1]; R=[json.loads(l) for l in open(d+"/log.jsonl")]
for s in sorted({r["stage"] for r in R}):
    for k in("adam","sr"):
        q=[r for r in R if r["stage"]==s and r["kind"]==k]
        if not q: continue
        n=len(q); w=max(1,min(100,n//4))
        for a in range(0,n,max(w,1)):
            b=q[a:a+w]
            if len(b)<w: continue
            e=np.array([r["e"] for r in b]); v=np.median([r["var"] for r in b])
            print(s,k,f"{a:4d}-{a+w-1:4d} E/N={e.mean():.6f}({e.std()/len(e)**.5:.6f}) rel={np.mean([r.get('rel') or np.nan for r in b]):+.2e} var={v:.3f} acc={np.mean([r['acc'] for r in b]):.2f} rhatmax={max(r['rhat'] for r in b):.3f} dt={np.median([r['dt'] for r in b]):.2f}")
