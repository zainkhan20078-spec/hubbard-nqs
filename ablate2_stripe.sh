#!/usr/bin/env bash
# combine the two winners; repeat the fast optimiser with another seed. Exact 4x4 cylinder, U/t = 8, ky = pi, 400 MinSR steps.
I=runs/stripe_val4x4_ky2/stageB_sr.msgpack
C="--Lx 4 --ne 7 --ky 2 --sweep 32 --Us 8 --stages C --sr 400 --snap --diag_shift 1e-3 --lr_sr 0.1 --clip 10"
r() { n=$1; shift; o=runs/abl_$n; bash keep.sh $o.log python -u train_stripe.py --out $o $C "$@"; ./w.sh python - $o <<'P'
import json,sys,numpy as np
E=json.load(open("exact_4x4_doped.json"))["cyl_U8"]["E"]; L=[json.loads(l) for l in open(sys.argv[1]+"/log.jsonl")]; L=[q for q in L if q["kind"]=="sr"]
if not L: print(sys.argv[1],"NO MinSR STEPS",flush=True); sys.exit()
f=lambda b:np.mean([q["E"] for q in b])/E-1
print(f"{sys.argv[1][9:]:22s} dE/|E| "+" ".join(f"{100*f(L[i:i+50]):6.3f}%" for i in range(0,len(L),50))+f" | last 50: var/N {np.median([q['var'] for q in L[-50:]])/16:.4f} S2 {np.mean([q['S2'] or 0 for q in L[-50:]]):.3f} {np.median([q['dt'] for q in L]):.2f}s/step",flush=True)
P
}
r fast_seed1 --init $I --adam 0 --seed 1
r fast_gen   --adam 300 --gen
echo ablation2 done
