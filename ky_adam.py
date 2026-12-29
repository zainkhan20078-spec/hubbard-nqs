import json,numpy as np
for o in ("ky0","walls1"):
    r=[json.loads(l) for l in open(f"runs/stripe_8x4_cyl_{o}/log.jsonl")]
    print(o,sorted({x["kind"] for x in r},key=str))
    d={x["step"]:x["e"] for x in r if x["kind"]=="adam"}
    for a in range(0,300,40):
        v=np.array([d[i] for i in range(a,a+40) if i in d])
        if len(v)>5: print("  adam %3d-%3d n %2d e %.5f +- %.5f"%(a,a+39,len(v),v.mean(),v.std()/len(v)**.5))
