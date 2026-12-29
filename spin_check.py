"""<S^2> and S(pi,pi) of every stored checkpoint of a run: does the late energy drift come with spin contamination?
    ./w.sh python spin_check.py --run runs/hubbard_6x6_hf --n 4096
"""
import os; os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.10")   # runs beside a training job
import argparse, glob, json, time
import numpy as np
from eval_6x6 import *

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--run", default="runs/hubbard_6x6_hf"); p.add_argument("--n", type=int, default=4096); p.add_argument("--stages", default="ABC"); b = p.parse_args()
    a = parser().parse_args(["--out", b.run]); [setattr(a, k, v) for k, v in json.load(open(f"{b.run}/config.json")).items()]; a.out, a.init = b.run, ""
    fn = f"{b.run}/spin.json"; R = json.load(open(fn)) if os.path.exists(fn) else {}; N = a.L ** 2
    sg = np.array([(-1) ** (x + y) for x in range(a.L) for y in range(a.L)])
    for st, U in zip(a.stages, a.Us):
        if st not in b.stages: continue
        names = ([f"stage{st}_adam"] if os.path.exists(f"{b.run}/stage{st}_adam.json") else []) + sorted(os.path.basename(f)[:-5] for f in glob.glob(f"{b.run}/snap_{st}_*.json")) + [f"stage{st}_sr"]
        for nm in names:
            if nm in R or not os.path.exists(f"{b.run}/{nm}.json"): continue
            t0 = time.time(); T = Trainer(a); T.load(nm); T.cfg["n_samples"] = b.n; T.build(U, n_chains=512, seed=777, burn=60)
            x = np.asarray(T.vs.samples).reshape(-1, 2 * N).astype(np.int32); v = []
            for i in range(0, len(x), 256): v.append(total_spin(T, x[i:i + 256], N, 256))
            m = np.array([q[0] for q in v]); s2, e = float(m.mean()), float(m.std(ddof=1) / len(m) ** .5); M = ((x[:, :N] - x[:, N:]) * sg).sum(1) ** 2 / 4 / N
            R[nm] = dict(U=U, S2=s2, err=e, median_block=float(np.median(m)), Spipi=float(M.mean()), Spipi_err=float(M.std() / len(M) ** .5), n=len(x), sec=time.time() - t0); json.dump(R, open(fn, "w"), indent=1)
            print(f"{nm:12s} U={U:g} S2={s2:.4f}({e:.4f}) median {np.median(m):.4f} S(pi,pi)={M.mean():.4f}({M.std()/len(M)**.5:.4f}) {time.time()-t0:.0f}s", flush=True)
