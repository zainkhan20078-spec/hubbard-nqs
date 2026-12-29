#!/usr/bin/env bash
# production, 8x4 open-x cylinder, both sectors
until [ -f runs/stripe_val_done ]; do sleep 5; done
for ky in 0 2; do
  o=runs/stripe_8x4_cyl; [ $ky = 2 ] && o=${o}_ky2
  ./w.sh python -u train_stripe.py --out $o --ky $ky > $o.log 2>&1 && ./w.sh python -u eval_stripe.py --run $o >> $o.log 2>&1
  grep -E "^stage|extrap|^done|Error" $o.log | cut -c1-400
done
touch runs/stripe_cyl_done
