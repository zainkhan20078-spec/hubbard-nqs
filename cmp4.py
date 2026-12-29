import json,numpy as np
for f,N in (('runs/abl_fast_gen/log.jsonl',16),('runs/stripe_8x4_cyl_ky2/log.jsonl',32)):
    d={}
    for l in open(f):
        r=json.loads(l)
        if r['U']==8 and r['kind']=='sr': d[r['step']]=r
    s=sorted(d); print(f,len(s))
    for i in range(0,len(s)-19,20): 
        if i<=100 or i%80==0: print('  ',s[i],'e %.5f'%np.mean([d[k]['e'] for k in s[i:i+20]]),'var/N %.4f'%np.median([d[k]['var']/N for k in s[i:i+20]]),'S2 %.3f'%np.mean([d[k]['S2'] for k in s[i:i+20]]))
