#!/usr/bin/env bash
# After queue4: frozen measurements of the C4v test, then the corrected half-filled chain (damping 1e-2 + spin penalty 0.1).
cd "$(dirname "$0")"
until grep -q "^done:\|Traceback" runs/c4v_B1.log 2>/dev/null; do sleep 10; done
for g in none M- M+ A2 B1; do ./w.sh python eval_6x6.py --run runs/c4v_$g --n_final 65536 > runs/c4v_${g}_eval.log 2>&1; done
echo "c4v measured"; touch runs/c4v_measured
./w.sh python train_6x6.py --out runs/hubbard_6x6_hf2 --ne 18 --init runs/hubbard_6x6_hf/stageA_sr.msgpack --adam 0 --sr 200 350 500 --lr_sr 0.05 --diag_shift 1e-2 --spin_pen 0.1 --seed 21 > runs/hf2.log 2>&1
./w.sh python eval_6x6.py --run runs/hubbard_6x6_hf2 > runs/hf2_eval.log 2>&1
./w.sh python eval_6x6.py --run runs/p6_both > runs/p6_both_eval.log 2>&1
./w.sh python spin_check.py --run runs/hubbard_6x6_hf2 --n 4096 > runs/hf2_spin.log 2>&1
touch runs/hf2_done; echo queue5 finished
