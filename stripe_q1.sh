#!/usr/bin/env bash
# validation against the exact 4x4 solution at the same 1/8 doping, both y-momentum sectors
until grep -q "bench done" bench_queue.log; do sleep 5; done
./w.sh python -u test_stripe.py > test_stripe.log 2>&1; echo "tests exit $?" >> test_stripe.log
for ky in 0 2; do
  ./w.sh python -u train_stripe.py --out runs/stripe_val4x4_ky$ky --Lx 4 --ne 7 --ky $ky --sweep 32 --adam 150 --sr 200 200 400 > runs/stripe_val4x4_ky$ky.log 2>&1
  ./w.sh python -u eval_stripe.py --run runs/stripe_val4x4_ky$ky --n_final 262144 --no_snaps >> runs/stripe_val4x4_ky$ky.log 2>&1
done
touch runs/stripe_val_done; tail -n 4 runs/stripe_val4x4_ky*.log
