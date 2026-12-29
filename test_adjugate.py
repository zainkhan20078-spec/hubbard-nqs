"""32-bit gradient of the determinant sum against exact 64-bit adjugates: regular, singular and doubly singular matrices, plus the 8x4 start states."""
from train_stripe import *
import model, model_stripe as ms
def adj(A):
    U,s,Vt=np.linalg.svd(A); n=len(s); c=np.array([np.prod(np.delete(s,i)) for i in range(n)]); return np.linalg.det(U)*np.linalg.det(Vt)*(Vt.T*c)@U.T
def grad(fn,A): return np.asarray(jax.vmap(jax.grad(lambda z:(lambda sl:sl[0]*jnp.exp(sl[1]))(fn(z))))(jnp.asarray(A,jnp.float32)),np.float64)
rng=np.random.default_rng(0); R=rng.standard_normal((64,14,14))/2; S1=R.copy(); S1[:,-1]=S1[:,0]+S1[:,1]; S2=S1.copy(); S2[:,-2]=S2[:,2]-S2[:,3]
g=ms.geometry(8,4,True); o,w=ms.shell_start(8,4,True,14,2); Z=[]
for _ in range(20000):
    A=o[0][np.sort(rng.choice(32,14,False))]*2; sv=np.linalg.svd(A,compute_uv=False)
    if sv[-1]<1e-12 and sv[-2]>1e-3: Z.append(A)
    if len(Z)==256: break
B=np.zeros((4000,28,28)); u1,d1=ms.uhf_start(8,4,True,14,1)[:2]
for t in range(4000): u,d=(o[0],o[0]) if t%2 else (u1,d1); B[t,:14,:14]=2*u[np.sort(rng.choice(32,14,False))]; B[t,14:,14:]=2*d[np.sort(rng.choice(32,14,False))]
sets=dict(start_states_28x28=B,regular=R,singular=S1,doubly_singular=S2,start_state_zeros=np.array(Z)); ok=True
for n,A in sets.items():
    ex=np.array([adj(a).T for a in A]); sc=np.abs(ex).max((1,2)) if n not in ("doubly_singular","start_states_28x28") else np.full(len(A),np.median(np.abs(ex).max((1,2)))) if n!="doubly_singular" else np.array([np.abs(adj(a)).max() for a in R])
    for nm,fn in (("old",model.safe_slogdet),("new",ms.safe_slogdet)):
        G=grad(fn,A); err=np.abs(G-ex).max((1,2))/sc; bad=~np.isfinite(err); print(f"{n:18s} {nm}: matrices {len(A)}, NaN {bad.sum()}, relative error median {np.nanmedian(err):.1e} max {np.nanmax(err):.1e}",flush=True)
        if nm=="new": ok&=not bad.any() and np.nanmax(err)<2e-2
print("PASS" if ok else "FAIL")
G=grad(ms.safe_slogdet,B); ex=np.array([adj(a).T for a in B]); own=np.abs(ex).max((1,2)); e=np.abs(G-ex).max((1,2)); fl=np.sort(own)[int(.05*len(own))]; md=np.median(own)
r=e/np.maximum(own,1e-6*md); i=np.argsort(-r)[:4]; print("28x28: own scale median %.1e max %.1e | error / own scale: median %.1e 99.9%% %.1e max %.1e"%(md,own.max(),np.median(r),np.quantile(r,.999),r.max()))
for j in i: s=np.linalg.svd(B[j],compute_uv=False); print("   worst: own/median %.1e err/median %.1e sv %s"%(own[j]/md,e[j]/md,s[-3:]))
print("28x28","PASS" if (e/np.maximum(own,md)).max()<1e-3 else "FAIL")
