import json,numpy as np
r=json.load(open('runs/stripe_8x4_cyl_ky2/eval.json'))['final']
for U in r:
    q=r[U]; m=np.array(q['stag_col']); e=np.array(q['stag_col_err']); h=np.array(q['hole_x']); h=(h+h[::-1])/2
    print('U',U,'holes',np.round(h[:4],4),'end-end*1000 %.2f +- %.2f'%(m[0,7]*1e3,e[0,7]*1e3),'cols1-3 vs 6-8 *1000 %.2f'%(m[:3,5:].mean()*1e3),'var/N %.4f'%(q['var']/32),'trim %.4f'%(q['var_trim']/32))
    print('   pair vv',[(k,round(p['vv_conn']*1e3,2),round(p['vv_conn_err']*1e3,2)) for k,p in q['pair'].items() if int(k)<6],'vh',[(p['vh_r'],round(p['vh_conn']*1e3,2),round(p['vh_conn_err']*1e3,2)) for k,p in q['pair'].items() if 'vh_r' in p and int(k)<6])
