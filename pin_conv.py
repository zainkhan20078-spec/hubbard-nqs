import json,numpy as np
r=[json.loads(l) for l in open("runs/stripe_8x4_cyl_pin/log.jsonl")]; e=np.array([x["e"] for x in r])
print(len(r),[round(e[a:a+50].mean(),5) for a in range(0,300,50)]); c,cov=np.polyfit(np.arange(150),e[-150:],1,cov=True); print("slope/100 steps %.1e +- %.1e"%(c[0]*100,cov[0,0]**.5*100)); print([x["S2"] for x in r[-3:]])
