#!/usr/bin/env bash
# After the doped trials: does a gentler MinSR stage lower the half-filled U=8 energy? Same start (stageC_sr), 150 steps each.
cd "$(dirname "$0")"
until grep -q "^done:\|Traceback" runs/d6_minus.log 2>/dev/null; do sleep 10; done
B="--ne 18 --stages C --Us 8 --adam 0 --sr 150 --snap --init runs/hubbard_6x6_hf/stageC_sr.msgpack --seed 11"
./w.sh python train_6x6.py --out runs/p6_control $B --lr_sr 0.03 > runs/p6_control.log 2>&1
./w.sh python train_6x6.py --out runs/p6_shift   $B --lr_sr 0.03 --diag_shift 1e-2 > runs/p6_shift.log 2>&1
./w.sh python train_6x6.py --out runs/p6_big     $B --lr_sr 0.03 --n_samples 8192 --n_chains 256 > runs/p6_big.log 2>&1
echo queue2 finished
