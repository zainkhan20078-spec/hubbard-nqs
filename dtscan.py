import json
R=[json.loads(l) for l in open('runs/stripe_8x4_cyl_ky2/log.jsonl')]
R=[r for r in R if r['kind']=='sr' and r['stage'] in 'BC']
prev=None
for r in R:
    d=r['dt']
    if prev is None or abs(d-prev)>0.4: print(r['stage'],r['step'],'dt %.2f'%d,'acc %.3f'%r['acc'],'wall %.0f'%r['wall'])
    prev=d
