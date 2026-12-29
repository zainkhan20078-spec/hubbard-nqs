"""C4v content of stored states: <g> for all eight operations and the weight of every irrep (they sum to 1).
    ./w.sh python c4v_check.py runs/d6_one runs/d6_plus runs/d6_minus --stages ABC
"""
import os; os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.10")
import argparse, json
import numpy as np
from eval_6x6 import *

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("runs", nargs="+"); p.add_argument("--stages", default="ABC"); p.add_argument("--n", type=int, default=8192); b = p.parse_args()
    for run in b.runs:
        a = parser().parse_args(["--out", run]); [setattr(a, k, v) for k, v in json.load(open(f"{run}/config.json")).items()]; a.out, a.init = run, ""; N = a.L ** 2; G = geometry(a.L); R = {}
        for st, U in zip(a.stages, a.Us):
            if st not in b.stages: continue
            T = Trainer(a); T.load(f"stage{st}_sr"); T.cfg["n_samples"] = b.n; T.build(U, n_chains=512, seed=991, burn=60)
            x = np.asarray(T.vs.samples).reshape(-1, 2 * N).astype(np.int32); lp = lambda y: np.asarray(T.vs._le.logpsi(T.vs.variables, jnp.asarray(y))); l0 = lp(x); g = np.ones((8, len(x)))
            for i in range(1, 8):
                y = np.zeros_like(x); y[:, np.concatenate([G["pg"][i], G["pg"][i] + N])] = x; g[i] = np.exp(lp(y) - l0).real * parity(x, G["pg"][i], N)
            w = {k: c @ g / 8 for k, c in G["chi"].items()}; w["E"] = 1 - sum(w.values())
            R[st] = dict(U=U, chars={c: float(np.mean([g[i].mean() for i in range(8) if G["pg_class"][i] == c])) for c in ("C2", "C4", "sv", "sd")}, weight={k: [float(v.mean()), float(v.std() / len(v) ** .5)] for k, v in w.items()})
            print(run, st, f"U={U:g}", {k: round(v, 3) for k, v in R[st]["chars"].items()}, {k: f"{v[0]:.3f}({v[1]:.3f})" for k, v in R[st]["weight"].items()}, flush=True)
        json.dump(R, open(f"{run}/c4v.json", "w"), indent=1)
