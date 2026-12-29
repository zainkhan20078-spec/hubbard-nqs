"""Exact checks of model_stripe.py before any training.   ./w.sh python test_stripe.py
1 start state: E(U=0) equals the Fermi-sea energy with zero variance, and <S^2> = 0 configuration by configuration
2 symmetry: psi(shifted / swapped / reflected x) = character * psi(x) including the fermionic sign, with random parameters
3 local energy: identical to NetKet's own operator
4 gradients finite, float32 vs float64"""
import os; os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80"); os.environ.setdefault("JAX_ENABLE_X64", "1")
import numpy as np, jax, jax.numpy as jnp, netket as nk
from model_stripe import *
rng = np.random.default_rng(0); ok = True
def conf(n, N, ne): return np.array([np.concatenate([np.isin(np.arange(N), rng.choice(N, ne, False)) for _ in (0, 1)]) for _ in range(n)]).astype(np.int32)
def parity(x, pm, N):
    s = np.ones(len(x))
    for b in (0, 1):
        for k in range(len(x)): q = pm[np.flatnonzero(x[k, b * N:(b + 1) * N])]; s[k] *= (-1) ** sum(int((q[i] > q[i + 1:]).sum()) for i in range(len(q)))
    return s
def rep(name, v, tol):
    global ok; good = bool(v <= tol); ok &= good; print(f"  {'PASS' if good else 'FAIL'}  {name}: {v:.2e} (tol {tol:.0e})", flush=True)
CASES = [dict(Lx=8, open_x=True, ne=14, ky=2), dict(Lx=8, open_x=True, ne=14, ky=0), dict(Lx=8, open_x=False, ne=14), dict(Lx=8, open_x=False, ne=14, xstep=1), dict(Lx=8, open_x=True, ne=14, ky=2, refl=1), dict(Lx=16, open_x=True, ne=28), dict(Lx=8, open_x=True, ne=14, ky=2, gen=True), dict(Lx=8, open_x=True, ne=14, start="walls1")]
for c in CASES:
    print(c); c = dict(Ly=4, features=8, blocks=1, n_det=8, dtype=jnp.float64, **c); m = StripeNQS(**c); geo = (c["Lx"], 4, c["open_x"]); g = geometry(*geo); N, ne = g["N"], c["ne"]
    x = conf(24, N, ne); p = m.init(jax.random.PRNGKey(1), jnp.asarray(x[:2])); ap = jax.jit(m.apply); le = LocalEnergy(geo, m.apply, 128)
    if c.get("start") is None:
        big = conf(400, N, ne); la = np.asarray(ap(p, big)).real; y = big[la > la.max() - 15]      # exact zeros of psi (forbidden by symmetry) have no local energy
        E0 = 2 * np.linalg.eigvalsh(hop_matrix(*geo))[:ne].sum()
        rep(f"U=0 local energy = {E0:.6f} for {len(y)} configurations with weight", np.abs(le(p, y, 0.0)[0] - E0).max(), 1e-6); rep("S^2 local estimator = 0 for every configuration", np.abs(le.spin2(p, y)).max(), 1e-6)
    leaves, tr = jax.tree.flatten(p); p = jax.tree.unflatten(tr, [v + 0.05 * rng.standard_normal(v.shape) for v in leaves]); l0 = np.asarray(ap(p, x))
    def sym(pm, ch, nm):
        y = np.zeros_like(x); y[:, np.concatenate([pm, pm + N])] = x; r = np.exp(np.asarray(ap(p, y)) - l0).real * parity(x, pm, N); rep(nm, np.abs(r - ch).max(), 1e-7)
    sym(g["ty"][1], np.cos(2 * np.pi * c.get("ky", 0) / 4), "y shift character")
    if c.get("refl"): sym(g["rx"], c["refl"], "x reflection character")
    if c.get("xstep"): sym(g["tx"][1], 1, "x shift character")
    rep("spin swap", np.abs(np.exp(np.asarray(ap(p, np.concatenate([x[:, N:], x[:, :N]], 1))) - l0).real - 1).max(), 1e-7)
    if c["Lx"] == 8:
        _, hi, H = make_system(geo, ne, 8.0); z = x[:4]; xp, me = H.get_conn_padded(jnp.asarray(z)); ref = np.asarray((me * jnp.exp(ap(p, xp.reshape(-1, 2 * N)).reshape(me.shape) - ap(p, z)[:, None])).sum(1)).real
        rep("local energy vs NetKet", np.abs(le(p, z, 8.0)[0] - ref).max(), 1e-6)
    gr = jax.grad(lambda q: ap(q, x).real.sum())(p); rep("gradient finite", 0.0 if all(bool(jnp.isfinite(v).all()) for v in jax.tree.leaves(gr)) else 1.0, 0.5)
    m32 = StripeNQS(**{**c, "dtype": jnp.float32}); a32 = np.asarray(m32.apply(jax.tree.map(lambda v: v.astype(jnp.float32), p), x)); d = np.abs(a32.real - l0.real); w = np.exp(2 * (l0.real - l0.real.max())); rep(f"float32 vs float64 log|psi|, weighted by |psi|^2 (worst random configuration {d.max():.1e})", float((w * d).sum() / w.sum()), 1e-2)
print("ALL PASS" if ok else "SOME FAILED"); raise SystemExit(0 if ok else 1)
