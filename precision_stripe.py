"""Trained torus state (step ~420), saved configurations: GPU 32-bit local energies with inner batch 512 and 256 against 64-bit arithmetic (CPU)."""
import os; os.environ["JAX_ENABLE_X64"] = "1"
import sys; from train_stripe import *
n = int(sys.argv[1]); d = "runs/test_gentle_old"; a = parser().parse_args([]); a.__dict__.update(json.load(open(f"{d}/config.json"))); a.out = d; T = Trainer(a); T.build(8.0)
x = np.load("runs/test_gentle_x.npy").reshape(-1, 64); x = x[:: max(1, len(x) // n)][:n]; idx = np.arange(len(np.load("runs/test_gentle_x.npy").reshape(-1, 64)))[:: max(1, len(np.load("runs/test_gentle_x.npy").reshape(-1, 64)) // n)][:n]
v64 = jax.tree.map(lambda q: jnp.asarray(q, jnp.float64) if jnp.issubdtype(q.dtype, jnp.floating) else q, T.vs.variables); m64 = T.model.clone(dtype=jnp.float64)
from model_stripe import LocalEnergy
f = lambda c, m, v: np.asarray(LocalEnergy(T.geo, m.apply, c)(v, x, 8.0)[0], float).ravel()
e = f(256, m64, v64); print("64-bit dtype of log psi:", m64.apply(v64, jnp.asarray(x[:2])).dtype, "n", len(x), "mean E/N", e.mean() / 32, flush=True); r = dict(n=len(x), E64=e.mean() / 32)
c = f(256, T.model, T.vs.variables); G = {"GPU32 batch 512": np.load("runs/test_gentle_e_0_512.npy").ravel()[idx], "GPU32 batch 256": np.load("runs/test_gentle_e_0_256.npy").ravel()[idx], "CPU32 batch 256": c}
for k, g in G.items():
    q = np.abs(g - e); r[k] = dict(mean=float((g - e).mean() / 32), median=float(np.median(q)), p99=float(np.quantile(q, .99)), max=float(q.max())); print(k, {a: f"{b:.2e}" for a, b in r[k].items()}, flush=True)
json.dump(r, open("runs/precision_stripe.json", "w"), indent=1)
