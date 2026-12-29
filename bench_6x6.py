"""Single-step runtime and peak VRAM on a 6x6 test batch (one variant per process: peak VRAM is cumulative).
    ./w.sh python bench_6x6.py bloch 32 2 none"""
import sys, shutil, time, json
from train_6x6 import *
orb, F, bl, pg = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; extra = sys.argv[5:]
shutil.rmtree("runs/bench6", ignore_errors=True)
a = parser().parse_args(["--out", "runs/bench6", "--orbitals", orb, "--features", str(F), "--blocks", str(bl), "--pg", pg, *extra]); T = Trainer(a)
if orb == "free": T.build(8.0, burn=1)
else: T.build(8.0, burn=5)
tx, st, step = T.make_step("sr", 100); bl_ = lambda f: (lambda t: (jax.block_until_ready(f()), time.time() - t)[1])(time.time())
def sam(): T.vs.reset(); return T.vs.samples
sam(); ts = bl_(sam); T.vs.local_estimators(None); te = bl_(lambda: T.vs.local_estimators(None)); step(st, 0); t = time.time(); n = 1 if orb == "free" else 3
for i in range(n): s, dp = step(st, i); jax.block_until_ready(dp)
tt = (time.time() - t) / n; r = dict(orbitals=orb, features=F, blocks=bl, pg=pg, chunk=a.chunk, params=n_params(T.vs.parameters), t_sample=ts, t_eloc=te, t_step=tt, vram=vram_gib(), hops=float(np.asarray(T.vs._le._valid(jnp.asarray(T.vs.samples.reshape(-1, 72), jnp.int32))).sum(1).mean()))
print(json.dumps(r), flush=True); open("bench_6x6.jsonl", "a").write(json.dumps(r) + "\n")
