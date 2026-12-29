#!/usr/bin/env bash
# one change at a time, exact 4x4 cylinder at U/t = 8, right sector; warm start = the same U/t = 4 checkpoint, 250 MinSR steps
I=runs/stripe_val4x4_ky2/stageB_sr.msgpack
C="--Lx 4 --ne 7 --ky 2 --sweep 32 --Us 8 --stages C --sr 250 --snap"
r() { n=$1; shift; o=runs/abl_$n; ./w.sh python -u train_stripe.py --out $o $C "$@" > $o.log 2>&1; ./w.sh python - $o <<'P'
import json,sys,numpy as np
E=json.load(open("exact_4x4_doped.json"))["cyl_U8"]["E"]; L=[json.loads(l) for l in open(sys.argv[1]+"/log.jsonl")]; L=[q for q in L if q["kind"]=="sr"]
f=lambda b:(np.mean([q["E"] for q in b])/E-1)*-1*-1
print(f"{sys.argv[1][9:]:22s} rel.err "+" ".join(f"{100*f(L[i:i+50]):6.3f}%" for i in range(0,len(L),50))+f" | last 50: var/N {np.median([q['var'] for q in L[-50:]])/16:.4f} S2 {np.mean([q['S2'] or 0 for q in L[-50:]]):.3f} acc {L[-1]['acc']:.2f} {np.median([q['dt'] for q in L]):.2f}s/step",flush=True)
P
}
r base        --init $I --adam 0
r clip10      --init $I --adam 0 --clip 10
r damp1e-3    --init $I --adam 0 --diag_shift 1e-3
r damp1e-3_lr10_clip10 --init $I --adam 0 --diag_shift 1e-3 --lr_sr 0.1 --clip 10
r nopen       --init $I --adam 0 --spin_pen 0
r refl        --init $I --adam 0 --refl 1
r samples8k   --init $I --adam 0 --n_samples 8192 --n_chains 256
r direct      --adam 300
r direct_gen  --adam 300 --gen
r direct_walls0 --adam 300 --start walls0
echo ablation done
