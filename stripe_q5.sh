#!/usr/bin/env bash
# after the main queue: pairing check on the exactly solved 4x4 cylinder, then more pairing data for the 8x4 states
trap '' HUP PIPE
echo "[$(date '+%F %T')] waiting for the main queue"
until [ -f runs/stripe_q4_done ] || grep -q "QUEUE STOPPED" stripe_q4.log; do sleep 30; done
echo "[$(date '+%F %T')] start pairing check 4x4"
bash keep.sh runs/pairs_4x4.log python -u pair_stripe.py --hours 0.25 --runs runs/val_pairs_4x4; echo "[$(date '+%F %T')] 4x4 rc=$?"
echo "[$(date '+%F %T')] start pairing 8x4"
bash keep.sh runs/pairs_8x4.log python -u pair_stripe.py --hours 3 --runs runs/stripe_8x4_cyl_ky2 runs/stripe_8x4_cyl_walls1 runs/stripe_8x4_cyl_ky0 runs/stripe_8x4_pbc; rc=$?
grep -E " n=|PAIRS DONE" runs/pairs_8x4.log | cut -c1-500; [ $rc = 0 ] && echo "pairs done" || echo "PAIR QUEUE STOPPED rc=$rc"
