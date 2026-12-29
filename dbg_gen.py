from train_stripe import *
import sys
def go(**k):
    a=parser().parse_args(["--out","runs/dbg"]+[z for n,v in k.items() for z in ([f"--{n}"] if v is True else [f"--{n}",str(v)])]); T=Trainer(a); T.vars=None; T.build(2.0)
    vs=T.vs; x=np.asarray(vs.samples).reshape(-1,2*T.N); xj=jnp.asarray(x,jnp.int32); f=lambda p,z:vs.model.apply(p,z) if hasattr(vs,"model") else T.model.apply(p,z); f=T.model.apply
    lp=np.asarray(jax.lax.map(lambda c:f(vs.variables,c),xj.reshape(-1,128,2*T.N))).ravel(); e=np.asarray(vs.local_estimators(None)).ravel()
    g=jax.jit(jax.vmap(jax.grad(lambda p,z:f({"params":p},z).real),(None,0))); bad={}; nb=np.zeros(len(x),bool)
    for t in range(0,2048,32):
        G=g(vs.parameters,xj[t:t+32])
        for path,v in jax.tree_util.tree_leaves_with_path(G):
            q=~np.isfinite(np.asarray(v)).reshape(32,-1).all(1); nb[t:t+32]|=q
            if q.any(): bad[jax.tree_util.keystr(path)]=bad.get(jax.tree_util.keystr(path),0)+int(q.sum())
    print(k,"log|psi| finite",np.isfinite(lp).all(),"min/max",lp.real.min(),lp.real.max(),"| E_loc nonfinite",(~np.isfinite(e)).sum(),"mean",np.nanmean(e),"| grads bad",nb.sum(),"of 2048",list(bad.items())[:6],flush=True)
go(gen=True,ky=2); go(gen=True,ky=0); go(gen=True,ky=0,pbc=True); go(gen=True,ky=2,start="walls1")
