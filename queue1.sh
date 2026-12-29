#!/usr/bin/env bash
# Runs after the half-filled training: measurements, then three short doped trials (same budget, different open-shell filling)
cd "$(dirname "$0")"
until grep -q "^done:\|Traceback" runs/hubbard_6x6_hf.log; do sleep 10; done
grep -q "^done:" runs/hubbard_6x6_hf.log || exit 1
./w.sh python eval_6x6.py --run runs/hubbard_6x6_hf 2>&1 | grep -v "^[WI][0-9]" > runs/hubbard_6x6_hf_eval.log
for d in "one 0" "plus 1" "minus -1"; do set -- $d
  ./w.sh python train_6x6.py --out runs/d6_$1 --ne 16 --det2 $2 --adam 100 --sr 100 100 200 --snap > runs/d6_$1.log 2>&1
done
echo queue1 finished
