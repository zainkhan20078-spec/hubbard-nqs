import numpy as np
from flax import serialization
d='runs/stripe_8x4_cyl_ky2/'; X=[]
for f in ('snap_C_0200','snap_C_0400','latest'):
    s=np.asarray(serialization.msgpack_restore(open(d+f+'.msgpack','rb').read())['sigma']).reshape(-1,64).astype(float); X.append(s)
x=np.concatenate(X); u,dn=x[:,:32],x[:,32:]
from model_stripe import geometry
g=geometry(8,4,False) if True else None
eta=np.asarray(g['eta']); XY=np.asarray(g['XY']); print('site order ok', all(XY[:,0]==np.repeat(np.arange(8),4)))
h=(1-(u+dn)).reshape(-1,8,4).mean(2); hs=(h+h[:,::-1])/2
print(len(x),'configs; holes/col, left-right averaged',np.round(hs.mean(0)[:4],3),'err',np.round(hs.std(0)[:4]/len(hs)**.5,3))
m=((u-dn)/2*eta).reshape(-1,8,4).sum(2); c=m[:,:,None]*m[:,None,:]; c=(c+c[:,::-1,::-1])/2
M=c.mean(0); E=c.std(0)/len(c)**.5
print('staggered column correlation'); print(np.round(M,2)); print('err'); print(np.round(E,2))
for r in range(1,8):
    v=np.mean([c[:,i,i+r] for i in range(8-r)],0); print('dist',r,'%.3f +- %.3f'%(v.mean(),v.std()/len(v)**.5))
lr=np.mean([c[:,i,j] for i in range(4) for j in range(4,8)],0); ll=np.mean([c[:,i,j] for i in range(4) for j in range(4) if i!=j]+[c[:,i,j] for i in range(4,8) for j in range(4,8) if i!=j],0)
print('same half %.3f +- %.3f   opposite halves %.3f +- %.3f'%(ll.mean(),ll.std()/len(ll)**.5,lr.mean(),lr.std()/len(lr)**.5))
