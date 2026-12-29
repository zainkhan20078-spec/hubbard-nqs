import json,sys,numpy as np
ex={k:v["E"] for k,v in json.load(open("exact_4x4_doped.json")).items()}
for run in sys.argv[1:]:
    L=[json.loads(l) for l in open(run+"/log.jsonl")]; 
    for U in (8.0,):
        r=[q for q in L if q["U"]==U and q["kind"]=="sr"]
        for i in range(0,len(r),max(1,len(r)//8)):
            b=r[i:i+len(r)//8]; print(f"{run} step {b[0]['step']:4d}-{b[-1]['step']:4d} rel {np.mean([q['E'] for q in b])/ex['cyl_U8']-1:+.3%} var/N {np.median([q['var'] for q in b])/16:.4f} acc {np.mean([q['acc'] for q in b]):.2f} S2 {np.mean([q['S2'] or 0 for q in b]):.3f}")
