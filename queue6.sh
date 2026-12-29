#!/usr/bin/env bash
# Main doped campaign: full curriculum (plain), measurements, then a short C4v stage and its measurement.
cd "$(dirname "$0")"
until [ -f runs/hf2_done ]; do sleep 10; done
S="--ne 16 --lr_sr 0.05 --diag_shift 1e-2 --spin_pen 0.1"
./w.sh python train_6x6.py --out runs/hubbard_6x6_doped $S --adam 300 --sr 200 300 450 --seed 31 > runs/doped.log 2>&1
./w.sh python train_6x6.py --out runs/hubbard_6x6_doped_c4v $S --stages C --Us 8 --adam 0 --sr 50 --snap --pg=B1 --init runs/hubbard_6x6_doped/stageC_sr.msgpack --seed 32 > runs/doped_c4v.log 2>&1
touch runs/doped_trained
./w.sh python eval_6x6.py --run runs/hubbard_6x6_doped > runs/doped_eval.log 2>&1
./w.sh python spin_check.py --run runs/hubbard_6x6_doped --n 4096 > runs/doped_spin.log 2>&1
touch runs/doped_measured
./w.sh python eval_6x6.py --run runs/hubbard_6x6_doped_c4v > runs/doped_c4v_eval.log 2>&1
touch runs/doped_done; echo queue6 finished
