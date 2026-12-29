# Torus result against (a) U=0 electrons on the same torus, (b) the three cylinder states, by column distance
import json, numpy as np
Lx,Ly,N=8,4,32
def free(pbc,n=14):
    H=np.zeros((N,N)); i=lambda x,y:(x%Lx)*Ly+y%Ly
    for x in range(Lx):
        for y in range(Ly):
            for a,b in ((x,y+1),(x+1,y)):
                if a<Lx or pbc: H[i(x,y),i(a,b)]-=1; H[i(a,b),i(x,y)]-=1
    H=np.where(H<0,-1.,0.) if not pbc else H; e,v=np.linalg.eigh(H); ef=e[n-1]; f=(e<ef-1e-9)*1.; s=abs(e-ef)<1e-9; f[s]=(n-f.sum())/s.sum()
    return (v*f)@v.T,s.sum(),f[s][0],2*(e*f).sum()/N
eta=np.array([(-1)**(x+y) for x in range(Lx) for y in range(Ly)]); ph=np.exp(2j*np.pi*np.outer(np.arange(Lx),np.repeat(np.arange(Lx),Ly))/Lx)
def prof(M,ring): # mean over pairs at column distance d, spread over the starting column
    return [np.mean(v:=[M[x,(x+d)%Lx] for x in range(Lx) if ring or x+d<Lx])*1e3 for d in range(Lx//2+1 if ring else Lx)],[np.std([M[x,(x+d)%Lx] for x in range(Lx) if ring or x+d<Lx])*1e3 for d in range(Lx//2+1 if ring else Lx)]
G,ns,fr,e0=free(True); print(f"U=0 torus: top shell {ns} levels, filling {fr:.3f}, E/N {e0:.5f}")
C=(np.diag(np.diag(G))-G*G)/2; Mf=(C*np.outer(eta,eta)).reshape(Lx,Ly,Lx,Ly).mean((1,3)); NNf=2*(np.diag(np.diag(G))-G*G)
sx=lambda A,piy: np.real(np.einsum('qi,ij,qj->q',ph*((-1)**np.tile(np.arange(Ly),Lx) if piy else 1),A,(ph*((-1)**np.tile(np.arange(Ly),Lx) if piy else 1)).conj()))/N
print('U=0  stag corr by distance e-3',np.round(prof(Mf,1)[0],2)); print('U=0  S(qx,pi)',np.round(sx(C,1),4)); print('U=0  N(qx,0)',np.round(sx(NNf,0),4))
r=json.load(open('runs/stripe_8x4_pbc/eval.json'))['final']['8']; M=np.array(r['stag_col']); m,s=prof(M,1)
print('U=8 torus stag by distance e-3',np.round(m,2),'spread over start column',np.round(s,2),'stat ~0.25')
S=np.array(r['Sq']).reshape(Lx,Ly); Se=np.array(r['Sq_err']).reshape(Lx,Ly); Q=np.array(r['Nq']).reshape(Lx,Ly); Qe=np.array(r['Nq_err']).reshape(Lx,Ly)
print('U=8 torus S(qx,pi)',np.round(S[:,2],4),'ratio 3pi/4:pi',round(S[3,2]/S[4,2],3),'+-',round(S[3,2]/S[4,2]*np.hypot(Se[3,2]/S[3,2],Se[4,2]/S[4,2]),3)); print('U=8 torus N(qx,0)',np.round(Q[:,0],4),'err',np.round(Qe[:,0],4))
for q in ('ky2','walls1','ky0'):
    c=json.load(open(f'runs/stripe_8x4_cyl_{q}/eval.json'))['final']['8']; a,b=prof(np.array(c['stag_col']),0); S=np.array(c['Sq']).reshape(Lx,Ly); Q=np.array(c['Nq']).reshape(Lx,Ly)
    print(f"cyl {q:7s} stag by distance",np.round(a,1),' S ratio',round(S[3,2]/S[4,2],3),' N(qx,0)',np.round(Q[:5,0],3),' static',np.round(np.array(c['Nq_static']).reshape(Lx,Ly)[:5,0],4))
bond=lambda c,L:(c['E']-8*c['docc']*N)/L # kinetic energy per bond
print('kinetic energy per bond: torus',round(r['kin']/64,5),' cylinders',[round(json.load(open(f'runs/stripe_8x4_cyl_{q}/eval.json'))['final']['8']['kin']/60,5) for q in ('ky2','walls1','ky0')],'(torus 64 bonds, cylinder 60)')
