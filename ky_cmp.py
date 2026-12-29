import json,numpy as np
def load(p):
    r=[json.loads(l) for l in open(p)]
    d={}
    for x in r:
        if float(x.get("U",8))==8: d[(x.get("phase",x.get("opt",x.get("stage"))),x["step"])]=x
    return d
print(list(json.loads(open("runs/stripe_8x4_cyl_ky0/log.jsonl").readline()).keys()))
for o in ("ky2","ky0","walls1"):
    d=load(f"runs/stripe_8x4_cyl_{o}/log.jsonl"); ph=sorted({k[0] for k in d},key=str)
    for p in ph:
        s=np.array(sorted(k[1] for k in d if k[0]==p)); e=np.array([d[(p,i)]["e"] for i in s])
        print(o,p,"steps",s[0],s[-1],"n",len(s))
        for a in range(0,s[-1]+1,100):
            m=(s>=a)&(s<a+100)
            if m.sum()>5: print("   %4d-%4d  mean e %.5f +- %.5f"%(a,a+99,e[m].mean(),e[m].std()/m.sum()**.5))
        if len(s)>150:
            q=s>s[-1]-150; c,cov=np.polyfit(s[q],e[q],1,cov=True); print("   slope last 150: %.2e +- %.1e per 100 steps"%(c[0]*100,cov[0,0]**.5*100))
