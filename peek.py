# rough look only: walker positions stored in the checkpoints (64 configurations each), no new sampling
import glob,json,numpy as np
from flax import serialization
for f in sorted(glob.glob('runs/stripe_8x4_cyl_ky2/snap_C_*.msgpack'))+['runs/stripe_8x4_cyl_ky2/latest.msgpack']:
    b=serialization.msgpack_restore(open(f,'rb').read()); s=b['sigma']
    s=np.asarray(s) if not isinstance(s,dict) else {k:getattr(v,'shape',v) for k,v in s.items()}
    if isinstance(s,dict): print(f,s); continue
    x=s.reshape(-1,64).astype(float); n=x[:,:32]+x[:,32:]; h=1-n.reshape(-1,8,4).mean(2)
    print(f.split('/')[-1],x.shape,json.load(open(f[:-8]+'.json')).get('progress'),'holes/col',np.round(h.mean(0),3),'err',np.round(h.std(0)/len(h)**.5,3))
