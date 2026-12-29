import json
for o in ("abl_fast_gen","stripe_val4x4_ky2","stripe_val4x4_ky0"):
    d=json.load(open(f"runs/{o}/eval.json"))["final"]
    for U,x in d.items():
        if float(U)==8 and "pair" in x: print(o,"E/N",round(x["E"]/16,6),x["pair_samples"],{r:{k:round(v*1e3,3) for k,v in p.items() if k not in("n","vh_r")} for r,p in x["pair"].items()})
