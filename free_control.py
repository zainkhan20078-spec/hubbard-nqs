# U = 0 control on the same 8x4 cylinder, 14 up + 14 down: how much of the hole band / spin flip do open ends alone give?
# degenerate top shell filled evenly (fractional), Wick contractions
import numpy as np
Lx,Ly=8,4; N=32; H=np.zeros((N,N)); i=lambda x,y:x*Ly+y%Ly
for x in range(Lx):
    for y in range(Ly):
        for a,b in ((x,y+1),(x+1,y)):
            if a<Lx: H[i(x,y),i(a,b)]=H[i(a,b),i(x,y)]=-1
e,v=np.linalg.eigh(H); ef=e[13]; f=np.where(e<ef-1e-9,1.,0.); s=abs(e-ef)<1e-9; f[s]=(14-f.sum())/s.sum()
print('top shell',s.sum(),'levels, filling',f[s][0]); G=(v*f)@v.T
n=2*np.diag(G); print('holes/col',np.round(1-n.reshape(8,4).mean(1),4))
C=(np.diag(np.diag(G))-G*G)/2                         # <Sz_i Sz_j> of uncorrelated electrons
eta=np.array([(-1)**(x+y) for x in range(Lx) for y in range(Ly)]); M=(C*np.outer(eta,eta)).reshape(8,4,8,4).mean((1,3))
print('stag col corr *1000'); print(np.round(M*1000,1))
import json; r=json.load(open('runs/stripe_8x4_cyl_ky2/eval.json'))['final']['8']; m=np.array(r['stag_col']); er=np.array(r['stag_col_err']); 
m=(m+m[::-1,::-1])/2; opp=m[:3,5:]; print('U=8 corner block (cols 1-3 vs 6-8) mean *1000',opp.mean()*1000,' U=0:',M[:3,5:].mean()*1000); print('U=8 end-end',m[0,7]*1000,'+-',er[0,7]*1000,'sigma',m[0,7]/er[0,7])
