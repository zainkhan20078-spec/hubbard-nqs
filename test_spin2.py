import os; os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]="0.06"
from eval_6x6 import *
a=parser().parse_args(["--out","runs/hubbard_6x6_hf"]); a.out="runs/hubbard_6x6_hf"
T=Trainer(a); T.load("snap_A_0300"); T.cfg["n_samples"]=256; T.build(2.0,n_chains=128,seed=5,burn=20)
x=np.asarray(T.vs.samples).reshape(-1,72).astype(np.int32); t=time.time(); v=T.vs._le.spin2(T.vs.variables,x); print("spin2",v.mean(),v.std()/16,time.time()-t); print("old  ",total_spin(T,x,36,256))
# exact singlet: zero the network -> bare reference
T.vs.variables=jax.tree.map(jnp.zeros_like,T.vs.variables)
try: v=T.vs._le.spin2(T.vs.variables,x); print("zero-network S2 max|.|",np.abs(v).max())
except Exception as e: print(e)
