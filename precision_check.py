"""Same trained state, same electron arrangements, local energy in 32-bit and in 64-bit arithmetic."""
import argparse, json, os, numpy as np, jax, jax.numpy as jnp
from train_6x6 import Trainer, parser
from model_6x6 import HubbardNQS, LocalEnergy
FN = "runs/precision_check.json"; out = json.load(open(FN)) if os.path.exists(FN) else {}      # finished states are kept, the rest is computed
for run, name, U, n in [("runs/hubbard_6x6_hf2", "stageC_sr", 8.0, 16384), ("runs/p6_both", "stageC_sr", 8.0, 16384), ("runs/hubbard_6x6_doped", "stageC_sr", 8.0, 16384),
                        ("runs/hubbard_6x6_doped", "stageA_sr", 2.0, 16384), ("runs/hubbard_6x6_doped_c4v", "stageC_sr", 8.0, 4096)]:
    if f"{run}/{name}" in out: continue
    a = parser().parse_args(["--out", run]); [setattr(a, k, v) for k, v in json.load(open(f"{run}/config.json")).items()]; a.out, a.init = run, ""
    T = Trainer(a); T.load(name); T.cfg["n_samples"] = n; T.build(U, n_chains=1024, seed=977, burn=30)
    x = T.vs.samples.reshape(-1, 72); v = T.vs.variables
    kw = dict(L=a.L, ne=a.ne, features=a.features, blocks=a.blocks, n_det=a.n_det, orbitals=a.orbitals, pg=a.pg, det2=a.det2)
    m64 = HubbardNQS(**kw, dtype=jnp.float64); v64 = jax.tree.map(lambda q: jnp.asarray(q, jnp.float64) if jnp.issubdtype(q.dtype, jnp.floating) else q, v)
    ch = 256 if a.pg == "none" else 64
    e32 = np.asarray(LocalEnergy(a.L, T.model.apply, ch)(v, x, U)[0], float).ravel(); e64 = np.asarray(LocalEnergy(a.L, m64.apply, ch)(v64, x, U)[0], float).ravel()
    d = (e32 - e64) / 36; r = dict(run=run, state=name, U=U, n=len(d), E32=e32.mean() / 36, E64=e64.mean() / 36, mean_diff=d.mean(), mean_diff_err=d.std() / len(d) ** .5, rms_diff=float((d ** 2).mean() ** .5), median_abs=float(np.median(abs(d))), max_abs=float(abs(d).max()), stat_err=e64.std() / 36 / len(d) ** .5)
    out[f"{run}/{name}"] = r; print({k: (f"{q:.3e}" if isinstance(q, float) and k not in ("E32", "E64", "U") else q) for k, q in r.items()}, flush=True)
    json.dump(out, open(FN, "w"), indent=1)
