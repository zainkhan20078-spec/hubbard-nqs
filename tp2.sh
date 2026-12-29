#!/usr/bin/env bash
export JAX_PLATFORMS=cpu; exec nice -n 19 taskset -c 0-7 ./w.sh python -u test_pairs2.py
