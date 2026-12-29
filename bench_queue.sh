#!/usr/bin/env bash
pkill -f '[t]est_stripe.py'; sleep 2
XLA_PYTHON_CLIENT_PREALLOCATE=false ./w.sh python -u test_stripe.py > test_stripe.log 2>&1; echo "tests exit $?" >> test_stripe.log
rm -f bench_stripe.jsonl
b() { ./w.sh python -u bench_stripe.py "$@" 2>&1 | grep -E '^\{|Error|error' | tail -3; }
b cyl8_base
b cyl8_general_det --gen
b cyl8_reflection --refl 1
b cyl8_small --features 32 --blocks 2 --n_det 4
b pbc8_base --pbc
b pbc8_xshift4 --pbc --xstep 4
b pbc8_all_shifts --pbc --xstep 1
b cyl16_base --Lx 16 --ne 28 --sweep 128
b cyl16_chunk256 --Lx 16 --ne 28 --sweep 128 --chunk 256
b cyl16_general_det --Lx 16 --ne 28 --sweep 128 --gen --chunk 256
echo bench done
