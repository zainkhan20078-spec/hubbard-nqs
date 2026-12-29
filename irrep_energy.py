"""Energy of the A2 and B1 parts of a trained state, without retraining: E_chi = <E_loc w>/<w>, w = (P_chi psi)/psi.
    ./w.sh python irrep_energy.py runs/d6_one runs/d6_plus runs/d6_minus --stages ABC --n 65536
"""
import os; os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.10")
import argparse, json, time
import numpy as np
from eval_6x6 import *

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("runs", nargs="+"); p.add_argument("--stages", default="ABC"); p.add_argument("--n", type=int, default=65536); p.add_argument("--irreps", nargs="+", default=["A2", "B1"]); b = p.parse_args()
    for run in b.runs:
        a = parser().parse_args(["--out", run]); [setattr(a, k, v) for k, v in json.load(open(f"{run}/config.json")).items()]; a.out, a.init = run, ""; N = a.L ** 2; G = geometry(a.L)
        fn = f"{run}/irrep_energy.json"; R = json.load(open(fn)) if os.path.exists(fn) else {}
        for st, U in zip(a.stages, a.Us):
            if st not in b.stages or st in R: continue
            t0 = time.time(); T = Trainer(a); T.load(f"stage{st}_sr"); T.cfg["n_samples"] = b.n; T.build(U, n_chains=512, seed=313, burn=60)
            s = np.asarray(T.vs.samples); C = s.shape[0]; x = s.reshape(-1, 2 * N).astype(np.int32); lp = lambda y: np.asarray(T.vs._le.logpsi(T.vs.variables, jnp.asarray(y))); l0 = lp(x); g = np.ones((8, len(x)))
            for i in range(1, 8):
                y = np.zeros_like(x); y[:, np.concatenate([G["pg"][i], G["pg"][i] + N])] = x; g[i] = np.exp(lp(y) - l0).real * parity(x, G["pg"][i], N)
            e = T.vs._le(T.vs.variables, x, U)[0]; E = e.mean(); q = lambda v: v.reshape(C, -1).mean(1); R[st] = r = dict(U=U, n=len(x), E=float(E), err=chain_err(q(e)))
            dd = {}
            for k in b.irreps:
                w = G["chi"][k] @ g / 8; m = w.mean(); v = q((e - E) * w) / m; d = v.mean(); z = q((e - E - d) * w) / m; dd[k] = z + d; r[k] = dict(weight=float(m), dE=float(d), dE_err=chain_err(z))
            sp = dd[b.irreps[1]] - dd[b.irreps[0]]; r["split"] = [float(sp.mean()), chain_err(sp)]; r["sec"] = time.time() - t0; json.dump(R, open(fn, "w"), indent=1)
            print(run, st, f"U={U:g} E/N={E/N:.6f}({r['err']/N:.6f}) " + " ".join(f"{k}: w={r[k]['weight']:.3f} E/N={(E+r[k]['dE'])/N:.6f}({r[k]['dE_err']/N:.6f})" for k in b.irreps) + f"  E({b.irreps[1]})-E({b.irreps[0]})={r['split'][0]:+.4f}({r['split'][1]:.4f}) total, {r['sec']:.0f}s", flush=True)
