import json,numpy as np
S=json.load(open("runs/hubbard_6x6_hf/spin.json")); R=json.load(open("runs/hubbard_6x6_hf/eval.json")); N=36
E={**R["snaps"],**{r["name"]:r for r in R["final"].values()}}
for U in (2,4,8):
    k=[n for n in S if S[n]["U"]==U]
    for n in k: print(f"{n:12s} U={U} E/N={E[n]['E']/N:.6f}({E[n]['err']/N:.6f}) var={E[n]['var']:.4f} S2={S[n]['S2']:.4f}({S[n]['err']:.4f}) Spipi={S[n]['Spipi']:.4f}({S[n]['Spipi_err']:.4f})")
    y=np.array([E[n]["E"] for n in k]); s=np.array([S[n]["S2"] for n in k]); v=np.array([E[n]["var"] for n in k]); e=np.array([E[n]["err"] for n in k])
    for nm,A in (("var",[v]),("S2",[s]),("var+S2",[v,s])):
        A=np.stack([np.ones(len(k))]+A,1)
        if len(k)<=A.shape[1]: continue
        w=1/e; c,*_=np.linalg.lstsq(A*w[:,None],y*w,rcond=None); chi=(((y-A@c)*w)**2).sum()/(len(k)-A.shape[1]); print(f"   fit {nm:7s} E0/N={c[0]/N:.6f} coef={np.round(c[1:],3)} chi2/dof={chi:.1f}")
