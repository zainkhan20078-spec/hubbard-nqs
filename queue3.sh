#!/usr/bin/env bash
# Fourth optimiser variant: same start and steps as queue2, training on H + 0.1 S^2
cd "$(dirname "$0")"
until grep -q "^done:\|Traceback" runs/p6_big.log 2>/dev/null; do sleep 10; done
./w.sh python train_6x6.py --out runs/p6_spin --ne 18 --stages C --Us 8 --adam 0 --snap --init runs/hubbard_6x6_hf/stageC_sr.msgpack --seed 11 --lr_sr 0.03 --sr 150 --spin_pen 0.1 > runs/p6_spin.log 2>&1
echo queue3 finished
