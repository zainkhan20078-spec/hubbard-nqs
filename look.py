import json,sys,numpy as np
R=json.load(open(sys.argv[1]))
for U,r in R['final'].items():
    N=len(r['n']); Lx=len(r['hole_x']); print('U',U,'keys',[k for k in r if not isinstance(r[k],list)])
    print({k:(round(v,6) if isinstance(v,float) else v) for k,v in r.items() if not isinstance(v,(list,dict))})
    print('hole_x',np.round(r['hole_x'],4),'err',np.round(r['hole_x_err'],4))
    M=np.array(r['stag_col']); E=np.array(r['stag_col_err']); print('stag_col*1000'); print(np.round(M*1000,1)); print('err*1000'); print(np.round(E*1000,1))
    print('Sz max',np.abs(r['sz']).max())
    S=np.array(r['Sq']).reshape(Lx,-1); Se=np.array(r['Sq_err']).reshape(Lx,-1); print('S(qx,pi)',np.round(S[:,2],4),'err',np.round(Se[:,2],4))
    Q=np.array(r['Nq']).reshape(Lx,-1); print('N(qx,0)',np.round(Q[:,0],4),'static',np.round(np.array(r['Nq_static']).reshape(Lx,-1)[:,0],4))
    print('pair',json.dumps(r['pair'])[:3000])
