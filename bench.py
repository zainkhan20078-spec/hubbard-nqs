import os; os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")
import time, sys, jax
from train_curriculum import *
for sym, K, F in (("flip", 1, 24), ("full", 1, 24), ("full", 2, 24)):
    a = parser().parse_args(["--out", "runs/bench", "--symmetry", sym, "--n_det", str(K), "--features", str(F), "--n_chains", "64", "--sweep", "24"])
    import shutil; shutil.rmtree("runs/bench", ignore_errors=True); T = Trainer(a); T.build(4.0); d = T.driver("sr", 100)
    for _ in range(3): d.reset_step(); s, dp = d.compute_loss_and_update(); d.update_parameters(dp)
    t = []; 
    for f in (lambda: jax.block_until_ready(T.vs.sample()), lambda: jax.block_until_ready(T.vs.local_estimators(T.ham))): T.vs.reset() if not t else None; t0 = time.time(); f(); t.append(time.time() - t0)
    t0 = time.time()
    for _ in range(5): d.reset_step(); s, dp = d.compute_loss_and_update(); d.update_parameters(dp); float(s.mean.real)
    print(f"{sym} K={K} F={F} params={n_params(T.vs.parameters)}: sample {t[0]:.2f}s  E_loc {t[1]:.2f}s  full SR step {(time.time()-t0)/5:.2f}s  peak {vram_gib():.2f}G", flush=True)
