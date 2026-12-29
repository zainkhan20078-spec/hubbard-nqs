"""Overall d-wave signal of the connected pair correlation, jackknifed as one number (distances are correlated); kinetic check with its error. CPU only."""
import glob,json,warnings,numpy as np
warnings.filterwarnings("ignore")
import pair_stripe as ps
from pair_stripe import *
out={}
for run in ["runs/stripe_8x4_cyl_ky2","runs/stripe_8x4_cyl_walls1","runs/stripe_8x4_cyl_ky0","runs/stripe_8x4_pbc"]:
    T=Trainer(load_run(run)); tag=f"{run}/pairs_"+hashlib.sha1(open(f"{run}/stageC_sr.msgpack","rb").read()).hexdigest()[:8]
    Z=[np.load(f) for f in sorted(glob.glob(tag+".[0-9]*.npz"))]
    wt=np.concatenate([np.full(len(z["P"]),float("gver" in z.files)) for z in Z]);G=np.concatenate([z["G"] for z in Z]);P=np.concatenate([z["P"] for z in Z])
    g=geometry(*T.geo);e=g["edges"];a,b=e.T;vert=g["XY"][a,0]==g["XY"][b,0];touch=np.array([[len(set(x)&set(y))>0 for y in e] for x in e])
    P=symmetrise(P,vert);Gm=(G+G.transpose(0,1,3,2))/2
    wick=lambda G:(G[0][np.ix_(a,a)]*G[1][np.ix_(b,b)]+G[0][np.ix_(b,a)]*G[1][np.ix_(a,b)]+G[0][np.ix_(a,b)]*G[1][np.ix_(b,a)]+G[0][np.ix_(b,b)]*G[1][np.ix_(a,a)])/2
    kb=np.array([-2*sum(q[a,b].sum() for q in Gm[t]) for t in range(len(Gm)) if wt[t]])
    W=wt.sum();tg=(Gm*wt[:,None,None,None]).sum(0);tp=P.sum(0);B=len(P)
    def stats(C):
        p=pair_profile(T,np.repeat(P.mean(0)[None],2,0),np.repeat(C[None],2,0),touch);far=lambda k,s,lo:[(s*v[k+"_conn"],v["n"]) for r,v in p.items() if k+"_conn" in v and (int(r) if k=="vv" else v["vh_r"])>=lo]
        m=lambda L:sum(x for x,_ in L)/len(L)
        o=[]
        for lo in (2,3,4):
            vv,vh=far("vv",1,lo),far("vh",-1,lo);D=m(vv+vh);S=m(vv+[(-x,n) for x,n in vh]);o+=[D,S]
        return np.array(o)
    full=stats(P.mean(0)-wick(tg/W));loo=np.array([stats((tp-P[t])/(B-1)-wick((tg-wt[t]*Gm[t])/(W-wt[t]))) for t in range(B)])
    err=np.sqrt((B-1)/B*((loo-loo.mean(0))**2).sum(0))
    kd=json.load(open(run+"/pair_more.json"))["kin_measured"]
    print(run,"kin bins",np.round(kb,3),"mean %.3f +- %.3f measured %.3f"%(kb.mean(),kb.std(ddof=1)/len(kb)**.5,kd))
    print("   d-wave r>=2,3,4: "+"  ".join("%.3f(%.3f)"%(full[i]*1e3,err[i]*1e3) for i in(0,2,4))+"   s-wave: "+"  ".join("%.3f(%.3f)"%(full[i]*1e3,err[i]*1e3) for i in(1,3,5)),"bins",B,flush=True)
    out[run]=dict(d=list(full[::2]),d_err=list(err[::2]),s=list(full[1::2]),s_err=list(err[1::2]),kin=float(kb.mean()),kin_err=float(kb.std(ddof=1)/len(kb)**.5),kin_measured=kd,bins=B,cut=[2,3,4])
json.dump(out,open("runs/pair_signal.json","w"),indent=1)
