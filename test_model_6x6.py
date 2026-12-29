"""Tests of model_6x6.py that need no training.  ./w.sh python test_model_6x6.py"""
import os; os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")
import itertools, json, sys
import numpy as np, jax, jax.numpy as jnp, netket as nk
from model_6x6 import *
D64 = dict(dtype=jnp.float64)
jit = lambda m: jax.jit(lambda p, y: m.apply(p, y))
def rnd(p, eps, seed=3): return jax.tree.map(lambda a: a + eps * jax.random.normal(jax.random.key(seed), a.shape, a.dtype), p)
def perm_config(x, pm, N):
    """Apply a site permutation to configurations; returns the fermionic reordering sign."""
    y = np.zeros_like(x); sg = np.ones(len(x))
    for b in range(len(x)):
        for s in (0, 1):
            q = pm[np.flatnonzero(x[b, s * N:(s + 1) * N])]; y[b, s * N + q] = 1
            sg[b] *= (-1) ** sum(q[i] > q[j] for i, j in itertools.combinations(range(len(q)), 2))
    return y, sg
def s2_local(m, p, x, N):
    f = jit(m); out = []
    for c in np.asarray(x).astype(int):
        u, d = c[:N], c[N:]; I = np.flatnonzero((u == 0) & (d == 1)); J = np.flatnonzero((u == 1) & (d == 0)); ys, sg = [], []
        for i in I:
            for j in J:                       # S+_i S-_j : dn->up on i, up->dn on j; c+_iu c_id c+_jd c_ju
                y = c.copy(); s = 1
                for a, k in ((j, 0), (j + N, 1), (i + N, 0), (i, 1)):
                    s *= (-1) ** y[:a].sum(); y[a] = k
                ys.append(y); sg.append(s)
        r = np.exp(np.asarray(f(p, jnp.asarray(np.array(ys))) - f(p, jnp.asarray(c[None])))).real
        out.append(len(I) + (r * sg).sum())
    return np.array(out)
def main():
    for L, ne, E0 in ((4, 8, -24.), (6, 18, -56.), (6, 16, -56.)):
        g, hi, ham = make_system(L, ne, 4.0); N = L * L; x = hi.random_state(jax.random.key(1), 256)
        for orb in ("bloch", "free"):
            m = HubbardNQS(L=L, ne=ne, orbitals=orb, features=8, **D64); p = m.init(jax.random.key(0), x[:1]); f = jit(m)
            l = np.asarray(f(p, x)).real; k = np.argsort(-l)[:48]; xs = np.asarray(x)[k]
            le = LocalEnergy(L, lambda q, y: m.apply(q, y), chunk=256); e, kin, D = le(p, xs, 0.0)
            p1 = p if True else p; e2 = s2_local(m, jax.tree.map(lambda a: a, p), xs[:6], N)
            msg = f"ok U=0 L={L} ne={ne} {orb:5s}: E_loc {e.min():.7f}..{e.max():.7f}  S^2 local {np.abs(e2).max():.1e}  params {n_params(p)}"
            single = ne * 2 < N and m.n_det == 2
            assert np.allclose(e, E0, atol=1e-5), (msg, "energy"); assert np.abs(e2).max() < 1e-6, (msg, "spin"); print(msg)
            # random parameters: exact translation and flip invariance, and E_loc against NetKet's own operator
            p = rnd(p, 0.1); y = xs[:16].astype(int); a0 = np.exp(np.asarray(f(p, y)))
            T = geometry(L)["trans"]; err = 0
            for t in (1, L, L + 2, 3 * L + 1):
                z, s = perm_config(y, T[t], N); err = max(err, np.abs(np.exp(np.asarray(f(p, z))) * s / a0 - 1).max())
            fl = np.abs(np.exp(np.asarray(f(p, np.concatenate([y[:, N:], y[:, :N]], 1)))) / a0 - 1).max()
            xp, me = ham.get_conn_padded(jnp.asarray(xs[:16])); v = np.asarray(jnp.stack([f(p, c) for c in xp])); en = (np.asarray(me) * np.exp(v - np.asarray(f(p, xs[:16]))[:, None])).sum(1).real
            ee = le(p, xs[:16], 4.0)[0]; print(f"   random parameters: translation {err:.1e}, spin swap {fl:.1e}, own E_loc vs NetKet {np.abs(en/ee-1).max():.1e}")
            assert err < 1e-6 and fl < 1e-6 and np.allclose(en, ee, rtol=1e-7)
    # C4v projection and character of the (18,18) reference
    N = 36; g, hi, _ = make_system(6, 18, 4.0); x = np.asarray(hi.random_state(jax.random.key(5), 256)).astype(int); G = geometry(6)
    m = HubbardNQS(features=8, **D64); p = m.init(jax.random.key(0), x[:1]); f = jit(m); x = x[np.argsort(-np.asarray(f(p, x)).real)[:8]]
    for i in (2, 4, 6):
        z, s = perm_config(x, G["pg"][i], N); r = (np.exp(np.asarray(f(p, z) - f(p, x))) * s).real; print(f"ok (18,18) reference character under {G['pg_class'][i]}: {r.min():+.6f}..{r.max():+.6f} (shell analysis: B1)")
        assert np.allclose(r, G["chi"]["B1"][i], atol=1e-6)
    m = HubbardNQS(features=8, pg="B1", **D64); p = rnd(m.init(jax.random.key(0), x[:1]), .1); f = jit(m)
    for i in range(1, 8):
        z, s = perm_config(x, G["pg"][i], N); r = (np.exp(np.asarray(f(p, z) - f(p, x))) * s).real; assert np.allclose(r, G["chi"]["B1"][i], atol=1e-6), (i, r)
    print("ok C4v projection: all 8 operations give the B1 characters with random parameters")
    # gradients
    for orb in ("bloch", "free"):
        m = HubbardNQS(features=8, orbitals=orb, **D64); p = rnd(m.init(jax.random.key(0), x[:1]), .03); q = lambda a: m.apply(a, x).real
        d = jax.tree.map(lambda a: jax.random.normal(jax.random.key(8), a.shape, a.dtype), p); h = 1e-6; add = lambda s: jax.tree.map(lambda a, b: a + s * b, p, d)
        ad = jax.jvp(q, (p,), (d,))[1]; e = float(jnp.max(jnp.abs(ad - (q(add(h)) - q(add(-h))) / (2 * h)) / (1 + jnp.abs(ad)))); print(f"ok gradient {orb}: mismatch {e:.1e}"); assert e < 1e-4
    a = jax.random.normal(jax.random.key(0), (2048, 36, 36), jnp.float32); s, l = safe_slogdet(a); s0, l0 = jnp.linalg.slogdet(a.astype(jnp.float64)); assert (s == s0).all(); print(f"ok 36x36 float32 slogdet, max error {float(jnp.abs(l-l0).max()):.1e}")
    print("ALL PASS")
if __name__ == "__main__": main()
