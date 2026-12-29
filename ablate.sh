source ~/nqs_env/bin/activate; export TF_CPP_MIN_LOG_LEVEL=3
run() { n=$1; shift; rm -rf runs/$n; python train_curriculum.py --out runs/$n --n_chains 128 --n_eval 16384 "$@" 2>&1 | grep -E "^(==|!!|done|Trace|.*Error)"; python show.py 30 runs/$n; }
run ab2_flip_s32 --symmetry flip --sweep 32 --adam 60 --sr 120 0 0 --stages A
run ab2_flip_s96 --symmetry flip --sweep 96 --adam 60 --sr 120 0 0 --stages A
timeout 200 bash -c "$(declare -f run); run ab2_full --symmetry full --sweep 32 --adam 30 --sr 60 0 0 --stages A"
