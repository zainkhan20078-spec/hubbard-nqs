import json, numpy as np
L=[json.loads(l) for l in open('runs/main/log.jsonl')]
for s in 'ABC':
    r=[x for x in L if x['stage']==s and x['kind']=='sr']; h=np.array([x['rhat'] for x in r]); a=np.array([x['acc'] for x in r]); t=[x for x in L if x['stage']==s]
    print(s,'steps',len(t),'first E',t[0]['E'],'rhat median %.4f frac<1.02 %.3f max %.3f'%(np.median(h),(h<1.02).mean(),h.max()),'acc last100 %.3f'%a[-100:].mean(),'min %.3f'%sum(x['dt']/60 for x in t))
a=[x for x in L if x['kind']=='adam']; print('adam end E',np.mean([x['E'] for x in a[-20:]]),'steps',len(L),len({(x['stage'],x['kind'],x['step']) for x in L}))
E=json.load(open('exact_energies.json')); print({k:(v['iters'],round(v['seconds']),v['residual_norm']) for k,v in E.items()})
P=json.load(open('precise.json')); 
for s in 'ABC': print(s,np.round(P[s]['corr'],4)[:12].tolist(),np.round(P[s]['corr_exact'],4)[:12].tolist())
