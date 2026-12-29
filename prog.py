import json,numpy as np
def load(f):
    d={}
    for l in open(f):
        r=json.loads(l)
        if r['U']==8: d[(r['kind'],r['step'])]=r
    return d
a=load('runs/stripe_8x4_cyl_ky0/log.jsonl'); b=load('runs/stripe_8x4_cyl_ky2/log.jsonl')
for k in('adam','sr'):
    s=sorted(x[1] for x in a if x[0]==k)
    if s:
        t=s[-20:]; print('ky0',k,'last step',s[-1],'mean e %.5f'%np.mean([a[k,i]['e'] for i in t]),'var/N %.4f'%np.median([a[k,i]['var']/32 for i in t]),'dt %.1f'%np.median([a[k,i]['dt'] for i in t]))
        if k=='sr':
            w=[i for i in t if (k,i) in b]
            if w: print('ky2 same steps mean e %.5f'%np.mean([b[k,i]['e'] for i in w]))
