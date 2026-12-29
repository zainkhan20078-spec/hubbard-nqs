import json,numpy as np
R={}
for o in ("ky2","walls1","ky0"):
    d=json.load(open(f"runs/stripe_8x4_cyl_{o}/eval.json"))["final"]; k=[k for k in d if float(k)==8][0]; R[o]=d[k]
    print(o,{q:R[o][q] for q in("E","err","var","var_err","var_trim","docc","docc_err","S2","S2_err")}); 
print(list(R["ky2"].keys())); s=R["ky2"].get("sec")
for o in R:
    x=R[o]
    def f(z,p=""):
        if isinstance(z,dict):
            for k,v in z.items(): f(v,p+"/"+k)
        elif isinstance(z,list) and np.array(z,dtype=object).ndim>=1:
            a=np.array(z,dtype=float) if all(not isinstance(i,(dict,str)) for i in z) else None
            if a is not None: G.setdefault(p,{})[o]=a
    G=globals().setdefault("G",{}); f(x["sec"] if isinstance(x["sec"],(dict,list)) else x)
print({p:next(iter(v.values())).shape for p,v in G.items()})
a,b=R["walls1"],R["ky2"]; print("dE/N walls1-ky2 %.6f, sigma %.6f"%((a["E"]-b["E"])/32,(a["err"]**2+b["err"]**2)**.5/32))
