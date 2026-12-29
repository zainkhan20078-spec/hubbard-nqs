"""One-step runtime and peak VRAM (one variant per process, peak VRAM is cumulative). Arguments are those of train_stripe.py.
    ./w.sh python bench_stripe.py NAME [train options]        appends to bench_stripe.jsonl"""
import sys, shutil
from train_stripe import *
name = sys.argv[1]; shutil.rmtree("runs/bench_stripe", ignore_errors=True); a = parser().parse_args(["--out", "runs/bench_stripe", *sys.argv[2:]]); T = Trainer(a); r = dict(name=name, args=" ".join(sys.argv[2:]))
try:
    T.build(8.0, burn=2); tx, st, step = T.make_step("sr", 100); tm = lambda f: (lambda t: (jax.block_until_ready(f()), time.time() - t)[1])(time.time())
    def sam(): T.vs.reset(); return T.vs.samples
    sam(); r["t_sample"] = tm(sam); T.vs.local_estimators(None); r["t_eloc_s2"] = tm(lambda: T.vs.local_estimators(None)); step(st, 0); t = time.time()
    for i in range(2): s, dp = step(st, i); jax.block_until_ready(dp)
    r.update(t_step=(time.time() - t) / 2, params=n_params(T.vs.parameters), vram=vram_gib(), chunk=a.chunk, n_samples=a.n_samples, acc=float(T.vs.sampler_state.acceptance))
except Exception as e:
    if "RESOURCE_EXHAUSTED" not in str(e): raise
    r.update(oom=True, vram=vram_gib())
print(json.dumps(r), flush=True); open("bench_stripe.jsonl", "a").write(json.dumps(r) + "\n")
