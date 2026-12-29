#!/usr/bin/env bash
until [ -f runs/stripe_cyl_done ]; do sleep 5; done
b() { ./w.sh python -u bench_stripe.py "$@" 2>&1 | grep -E '^\{|Error' | tail -3; }
b cyl16_k4_f32 --Lx 16 --ne 28 --sweep 128 --chunk 256 --features 32 --blocks 2 --n_det 4
b cyl16_k4_f32_1024 --Lx 16 --ne 28 --sweep 128 --chunk 256 --features 32 --blocks 2 --n_det 4 --n_samples 1024
b cyl16_k4_f32_1024_nopen --Lx 16 --ne 28 --sweep 128 --chunk 256 --features 32 --blocks 2 --n_det 4 --n_samples 1024 --spin_pen 0
run() { o=$1; shift; ./w.sh python -u train_stripe.py --out $o "$@" > $o.log 2>&1 && ./w.sh python -u eval_stripe.py --run $o >> $o.log 2>&1; grep -E "^stage|extrap|^done|Error" $o.log | cut -c1-400; }
# start from a self-consistent filled-stripe mean-field state directly at U/t = 8: does it end lower than the curriculum?
run runs/stripe_8x4_cyl_walls1 --start walls1 --Us 8 --stages C --adam 300 --sr 800
run runs/stripe_8x4_pbc --pbc
touch runs/stripe_q3_done
