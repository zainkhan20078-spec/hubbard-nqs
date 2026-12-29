source ~/nqs_env/bin/activate; export TF_CPP_MIN_LOG_LEVEL=3
run() { n=$1; shift; rm -rf runs/$n; python train_curriculum.py --out runs/$n --n_chains 64 --sweep 24 --n_eval 32768 --adam 60 --sr 150 0 0 --stages A "$@" 2>&1 | grep -E "^(==|!!|Trace|.*Error)" | sed "s/^/$n  /"; python show.py 50 runs/$n; }
run h_full_lr03   --symmetry full
run h_full_lr10   --symmetry full --lr_sr 0.1
run h_full_lr03_m --symmetry full --lr_sr 0.03 --momentum 0.8
run h_flip_lr10   --symmetry flip --lr_sr 0.1
