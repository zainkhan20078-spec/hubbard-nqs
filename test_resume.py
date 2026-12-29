# interrupted measurement vs uninterrupted, 4x4 run with trained weights, CPU
import os,glob,sys,numpy as np,importlib
import eval_stripe as old, eval_new as new
old.vram_gib=new.vram_gib=lambda: 0.0   # no such statistic on the CPU
def T():
    a=old.load_run("runs/abl_fast_gen"); t=old.Trainer(a); t.load("stageC_sr"); t.cfg["chunk"]=32; return t
kw=dict(n_chains=16,n_pair=32); part="/tmp/part_test"; [os.remove(f) for f in glob.glob(part+".*")]
A=old.measure(T(),8.0,128,True,**kw); B=new.measure(T(),8.0,128,True,**kw)
keys=[k for k in A if k not in("sec","vram")]; print("no-interruption identical to old code:",all(A[k]==B[k] for k in keys),[k for k in keys if A[k]!=B[k]])
t=T(); f=t.__class__.build
class Stop(Exception): pass
sv=np.savez; cnt=[0]
def boom(*x,**k):
    sv(*x,**k); cnt[0]+=1
real=os.replace
def rp(a,b):
    real(a,b)
    if "part_test" in b and b.endswith(".1.npz"): raise Stop
new.os.replace=rp
try: new.measure(T(),8.0,128,True,batch=32,part=part,**kw); print("did not stop")
except Stop: print("stopped after 2 of 4 batches:",sorted(glob.glob(part+".*")))
new.os.replace=real
C=new.measure(T(),8.0,128,True,batch=32,part=part,**kw)
E=np.concatenate([np.load(f"{part}.{i}.npz")["E"] for i in range(4)],1)
print("n",C["n"],"batches distinct:",len({round(float(E[:,i*2:(i+1)*2].sum()),6) for i in range(4)}),"E matches files:",np.isclose(E.mean(),C["E"]))
print("E old %.4f(%.4f) resumed %.4f(%.4f)  exact -11.2336ish"%(A["E"],A["err"],C["E"],C["err"]),"rhat",C["rhat"],"hole",np.round(C["hole_x"],3))
[os.remove(f) for f in glob.glob(part+".*")]
