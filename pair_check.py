import json,numpy as np
X=json.load(open('exact_pairs_4x4.json'))['pairs']; M=json.load(open('runs/val_pairs_4x4/pair_more.json')); print('configs',M['pair_samples'],'batches',M['batches'])
z=[]
for tag,pr in [('all',M['pair'])]+[(f'half{i+1}',h) for i,h in enumerate(M['halves'])]:
    for kd in ('vv','vh'):
        for r,v in pr.items():
            if kd not in v: continue
            d=float(r) if kd=='vv' else v['vh_r']; k=f'{kd}_{d:g}'
            if k not in X: continue
            for key,ex in (('',X[k]['P']),('_conn',X[k]['conn'])):
                m,e=v[kd+key]*1e3,v[kd+key+'_err']*1e3; s=(m-ex*1e3)/e; print(f"{tag:6s} {k:7s}{key:6s} {m:7.3f} +- {e:.3f}  exact {ex*1e3:7.3f}  z {s:+.2f}"); 
                if tag=='all' and key: z.append(s)
print('chi2 (connected)',round(sum(np.square(z)),2),'for',len(z),'numbers')
