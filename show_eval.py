import json,sys,numpy as np
R=json.load(open(sys.argv[1]+"/eval.json")); N=36
for k,r in R["final"].items():
    print(f"U={k} n={r['n']} E/N={r['E']/N:.6f}({r['err']/N:.6f}) Var/N2={r['var']/N**2:.3e} var={r['var']:.4f} trim={r['var_trim']:.4f} D={r['docc']:.5f}({r['docc_err']:.5f}) K={r['kin']:.3f}({r['kin_err']:.3f}) rhat={r['rhat']:.4f} tau={r['tau']:.2f} acc={r['acc']:.3f} hop={r['acc_hop_only']:.3f} S2={r['S2']:.4f}({r['S2_err']:.4f}) Sq(pi,pi)={r['Sq'][21]:.4f}({r['Sq_err'][21]:.4f}) sec={r['sec']:.0f} vram={r['vram']:.2f}")
    print("  pg",{c:[[round(x,4) for x in q] for q in v] for c,v in r['pg'].items()})
    print("  Nq",np.round(np.array(r['Nq']).reshape(6,6),4).tolist()); print("  Cs",np.round(np.array(r['spin_corr'])[:6],4).tolist())
for k,s in R["snaps"].items(): print(k,f"{s['E']/N:.6f}({s['err']/N:.6f}) var={s['var']:.4f}({s['var_err']:.4f})")
for k,x in R["extrap"].items(): print("extrap",k,x["E0"]/N,x["err"]/N,"sys",(x["sys"] or 0)/N,"chi2",x["chi2_dof"],"loo",[round(q/N,6) for q in x["loo"]])
