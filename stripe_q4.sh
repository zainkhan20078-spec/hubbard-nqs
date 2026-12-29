#!/usr/bin/env bash
# production, 8x4, 1/8 doping. Settings chosen on the exact 4x4 cylinder (ablate_stripe.log, ablate2_stripe.log): general determinant + fast optimiser.
F="--gen --diag_shift 1e-3 --lr_sr 0.1 --clip 10"
run() { o=$1; ex=$2; shift 2; echo "[$(date '+%F %T')] start $o"; bash keep.sh $o.log python -u train_stripe.py --out $o $F "$@" && bash keep.sh $o.log python -u eval_stripe.py --run $o $ex; rc=$?; grep -E "^stage|extrap|^done|not a driver" $o.log | cut -c1-400; echo "[$(date '+%F %T')] end $o rc=$rc"; [ $rc = 0 ] || { echo "QUEUE STOPPED at $o"; exit 1; }; }
best() { ./w.sh python - "$@" <<'P'
import json,sys
r={}
for o in sys.argv[1:]:
    try: d=json.load(open(o+"/eval.json"))["final"]; k=[k for k in d if float(k)==8][0]; r[o]=d[k]["E"]
    except Exception as e: print(o,e,file=sys.stderr)
print(min(r,key=r.get))
P
}
K0=runs/stripe_8x4_cyl_ky0; K2=runs/stripe_8x4_cyl_ky2
run $K2 "" --ky 2 --sr 150 150 800                                  # spec curriculum 2 -> 4 -> 8
run $K0 "--no_snaps" --ky 0 --Us 8 --stages C --adam 300 --sr 600   # other symmetry sector, straight at U = 8
B=$(best $K0 $K2); [ -n "$B" ] || { echo "QUEUE STOPPED: no cylinder energy"; exit 1; }; ky=${B: -1}; echo "lowest cylinder: $B (ky $ky)"
run runs/stripe_8x4_cyl_walls1 "--no_snaps" --ky $ky --start walls1 --Us 8 --stages C --adam 300 --sr 600   # independent start from a filled-stripe mean-field state
run runs/stripe_8x4_cyl_pin "--no_snaps" --ky $ky --mag --pin 0.25 --spin_pen 0 --init $B/latest.msgpack --Us 8 --stages C --adam 0 --sr 300
run runs/stripe_8x4_pbc "--no_snaps" --pbc --Us 8 --stages C --adam 300 --sr 600
touch runs/stripe_q4_done; echo "queue done"
