#!/usr/bin/env bash
# rest of the plan in gentle mode (rests 1.5 times as long as it works): torus from its checkpoint, its measurement, then the pairing runs
trap '' HUP PIPE
export GENTLE=1.5
F="--gen --diag_shift 1e-3 --lr_sr 0.1 --clip 10"; o=runs/stripe_8x4_pbc
say() { echo "[$(date '+%F %T')] $*"; }
if [ ! -f runs/stripe_q4_done ]; then
  say "start $o"
  bash keep.sh $o.log python -u train_stripe.py --out $o $F --pbc --Us 8 --stages C --adam 300 --sr 600 && bash keep.sh $o.log python -u eval_stripe.py --run $o --no_snaps; rc=$?
  grep -E "^stage|^done|not a driver" $o.log | cut -c1-400; say "end $o rc=$rc"; [ $rc = 0 ] || { echo "QUEUE STOPPED at $o"; exit 1; }
  touch runs/stripe_q4_done
fi
say "start pairing check 4x4"
bash keep.sh runs/pairs_4x4.log python -u pair_stripe.py --hours 0.85 --runs runs/val_pairs_4x4; say "4x4 rc=$?"
say "start pairing 8x4"
bash keep.sh runs/pairs_8x4.log python -u pair_stripe.py --hours 5 --runs runs/stripe_8x4_cyl_ky2 runs/stripe_8x4_cyl_walls1 runs/stripe_8x4_cyl_ky0 runs/stripe_8x4_pbc; rc=$?
grep -E " n=|PAIRS DONE" runs/pairs_8x4.log | cut -c1-500; [ $rc = 0 ] && echo "pairs done" || echo "PAIR QUEUE STOPPED rc=$rc"
