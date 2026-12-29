#!/usr/bin/env bash
# After queue3: (1) damping + spin penalty together, half filling U=8; (2) doped C4v test at equal wall time (20 min each).
cd "$(dirname "$0")"
until grep -q "^done:\|Traceback" runs/p6_spin.log 2>/dev/null; do sleep 10; done
./w.sh python train_6x6.py --out runs/p6_both --ne 18 --stages C --Us 8 --adam 0 --snap --init runs/hubbard_6x6_hf/stageC_sr.msgpack --seed 11 --lr_sr 0.03 --sr 150 --diag_shift 1e-2 --spin_pen 0.1 > runs/p6_both.log 2>&1
S="--ne 16 --stages C --Us 8 --adam 0 --snap --init runs/d6_one/stageC_sr.msgpack --seed 11 --lr_sr 0.03 --diag_shift 1e-2"
for g in none M- M+ A2 B1; do
  ./w.sh python train_6x6.py --out runs/bench6/t_$g $S --pg=$g --sr 14 > runs/bench6/t_$g.log 2>&1
  n=$(python3 -c "
import json,statistics as s
d=s.median([json.loads(l)['dt'] for l in open('runs/bench6/t_$g/log.jsonl')][4:]); print(max(20,round(1200/d)))")
  echo "$g steps=$n"
  ./w.sh python train_6x6.py --out runs/c4v_$g $S --pg=$g --sr $n > runs/c4v_$g.log 2>&1
done
echo queue4 finished
