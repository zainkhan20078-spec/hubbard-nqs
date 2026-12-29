import json,sys,numpy as np
rows={}
for l in open('runs/stripe_8x4_cyl_ky2/log.jsonl'):
    r=json.loads(l); rows[(r['stage'],r['kind'],r['step'])]=r
for st in 'ABC':
    R=[r for k,r in sorted(rows.items()) if k[0]==st and k[1]=='sr']
    for i in range(0,len(R),20):
        b=R[i:i+20]
        e=np.array([r['e'] for r in b]); v=np.array([r['var'] for r in b])/32
        s=[r.get('S2',r.get('s2',np.nan)) for r in b]
        print(st,b[0]['step'],b[-1]['step'],'e %.5f +- %.5f'%(e.mean(),e.std()/len(e)**.5),'var med %.4f max %.4f'%(np.median(v),v.max()),'S2 %.3f'%np.nanmean(s),'dt %.2f'%np.median([r['dt'] for r in b]))
