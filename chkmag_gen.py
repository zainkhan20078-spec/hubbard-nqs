"""Edge-field symmetry check (CPU): psi is invariant under shift x swap, NOT under either alone, and <Sz> of the edge site can be non-zero."""
import os; os.environ["JAX_ENABLE_X64"]="1"; os.environ["JAX_PLATFORMS"]="cpu"
import numpy as np, jax, jax.numpy as jnp
from model_stripe import *
rng=np.random.default_rng(0); N,ne=32,14; geo=(8,4,True); g=geometry(*geo)
x=np.array([np.concatenate([np.isin(np.arange(N),rng.choice(N,ne,False)) for _ in (0,1)]) for _ in range(12)]).astype(np.int32)
def par(x,pm):
    s=np.ones(len(x))
    for b in (0,1):
        for k in range(len(x)): q=pm[np.flatnonzero(x[k,b*N:(b+1)*N])]; s[k]*=(-1)**sum(int((q[i]>q[i+1:]).sum()) for i in range(len(q)))
    return s
for ky in (0,2):
    m=StripeNQS(ne=ne,features=8,blocks=1,n_det=2,ky=ky,mag=True,gen=True,dtype=jnp.float64); p=m.init(jax.random.PRNGKey(1),jnp.asarray(x[:2])); lv,tr=jax.tree.flatten(p)
    p=jax.tree.unflatten(tr,[v+.05*rng.standard_normal(v.shape) for v in lv]); f=lambda z: np.asarray(m.apply(p,jnp.asarray(z))); l0=f(x); pm=g["ty"][1]
    y=np.zeros_like(x); y[:,np.concatenate([pm,pm+N])]=x; sw=lambda z: np.concatenate([z[:,N:],z[:,:N]],1); r=lambda z,s: np.exp(f(z)-l0).real*s; ch=np.cos(np.pi*ky/2)
    print(f"ky={ky}: shift x swap error {np.abs(r(sw(y),par(x,pm))-ch).max():.1e} (must be 0); shift alone {np.abs(r(y,par(x,pm))-ch).max():.1e}, swap alone {np.abs(r(sw(x),1)-1).max():.1e} (must NOT be 0)")
le=LocalEnergy(geo,m.apply,64,0.25,0); a=le(p,x,8.0)[0]; b=LocalEnergy(geo,m.apply,64)(p,x,8.0)[0]; z=(x[:,:N]-x[:,N:])/2
print("field term error", np.abs(a-b+0.25*(z[:,:4]*g["eta"][:4]).sum(1)).max())
