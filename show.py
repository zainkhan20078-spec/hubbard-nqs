import json, sys
for d in sys.argv[2:]:
    r = [json.loads(l) for l in open(f"{d}/log.jsonl")]; k = int(sys.argv[1]); print("##", d, "steps", len(r))
    for i in range(0, len(r), k):
        b = r[i:i + k]; m = lambda q: sum(x[q] for x in b) / len(b)
        print(f"  {b[0]['stage']} {b[0]['kind']} {b[0]['step']:4d}-{b[-1]['step']:4d} <E>={m('E'):.4f} rel={m('rel'):+.2e} var={m('var'):.4f} rhat={m('rhat'):.3f} acc={m('acc'):.2f} dt={sorted(x['dt'] for x in b)[len(b)//2]:.2f}")
