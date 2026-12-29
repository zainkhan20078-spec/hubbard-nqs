"""Correctness tests that do not rely on training. Run: ./w.sh python test_model.py"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")
import itertools, json, sys
import numpy as np, jax, jax.numpy as jnp, netket as nk
from model import *
from exact_diag import hop_matrix, edges

def local_energy(ham, logpsi, x):
    xp, me = ham.get_conn_padded(x)
    flat = xp.reshape(-1, 32); flat = jnp.concatenate([flat, flat[:(-len(flat)) % 512]])
    lp = jnp.concatenate([logpsi(c) for c in flat.reshape(-1, 512, 32)])[:xp.shape[0] * xp.shape[1]].reshape(xp.shape[:2])
    return np.asarray((me * jnp.exp(lp - logpsi(x)[..., None])).sum(-1))

def test_graph():
    g, *_ = make_system(4.); assert sorted(tuple(sorted(map(int, e))) for e in g.edges()) == edges(); print("ok graph")

def test_free_fermions():
    """U=0: every variant must be an exact eigenstate, E_loc = -24 on every configuration."""
    g, hi, ham = make_system(0.0); x = hi.random_state(jax.random.key(1), 512)
    for sym in ("none", "flip", "full"):
        m = BackflowNQS(symmetry=sym, n_det=1, dtype=jnp.float64); p = m.init(jax.random.key(0), x[:1])
        f = jax.jit(lambda y: m.apply(p, y)); l = f(x).real; keep = np.asarray(l > l.max() - 12)
        e = local_energy(ham, f, x)[keep]
        print(f"ok U=0 {sym}: E_loc in [{e.real.min():.8f}, {e.real.max():.8f}] over {keep.sum()} configs, near-zero amplitude: {float((l < l.max() - 25).mean()):.0%}"); assert keep.sum() > 50 and np.allclose(e, -24, atol=1e-5), sym

def test_gradients():
    """Autodiff vs finite differences, and finite gradients on configurations where a determinant is exactly 0."""
    g, hi, ham = make_system(4.); x = hi.random_state(jax.random.key(4), 2048)
    m = BackflowNQS(symmetry="flip", dtype=jnp.float64); p = m.init(jax.random.key(0), x[:1])
    f = lambda q, y: m.apply(q, y).real
    G = jax.vmap(jax.grad(f), (None, 0))(p, x); assert all(np.isfinite(l).all() for l in jax.tree.leaves(G))
    p = jax.tree.map(lambda a: a + 0.05 * jax.random.normal(jax.random.key(3), a.shape, a.dtype), p)
    d = jax.tree.map(lambda a: jax.random.normal(jax.random.key(8), a.shape, a.dtype), p); y = x[:32]; h = 1e-6
    ad = jax.jvp(lambda q: f(q, y), (p,), (d,))[1]
    fd = (f(jax.tree.map(lambda a, b: a + h*b, p, d), y) - f(jax.tree.map(lambda a, b: a - h*b, p, d), y)) / (2*h)
    e = float(jnp.max(jnp.abs(ad - fd) / (1 + jnp.abs(fd)))); print(f"ok gradients: finite everywhere, FD mismatch {e:.1e}"); assert e < 1e-4

def test_symmetry():
    """Random parameters: projected psi must be invariant (incl. fermionic sign) under the group."""
    g, hi, ham = make_system(4.); x = np.asarray(hi.random_state(jax.random.key(2), 64)).astype(int)
    m = BackflowNQS(symmetry="full", dtype=jnp.float64); p = m.init(jax.random.key(0), x[:1])
    p = jax.tree.map(lambda a: a + 0.1 * jax.random.normal(jax.random.key(3), a.shape, a.dtype), p)
    psi0 = np.exp(np.asarray(m.apply(p, x)))
    perms, _ = symmetry_group("trans"); pm = perms[6]; y = np.zeros_like(x); sg = np.ones(len(x))
    for b in range(len(x)):
        for s in (0, 1):
            q = pm[np.flatnonzero(x[b, s*16:(s+1)*16])]; y[b, s*16 + q] = 1
            sg[b] *= (-1) ** sum(q[i] > q[j] for i, j in itertools.combinations(range(8), 2))
    r = np.exp(np.asarray(m.apply(p, y))) * sg / psi0; assert np.allclose(r, 1, atol=1e-6); print("ok translation+sign invariance")
    r = np.exp(np.asarray(m.apply(p, np.concatenate([x[:, 16:], x[:, :16]], 1)))) / psi0; assert np.allclose(r, 1, atol=1e-6); print("ok spin-flip invariance")

def test_sampler():
    """Chains must reproduce |psi|^2 for a known distribution: compare against exact sampling on hop-only and mixed rules."""
    g, hi, _ = make_system(4.)
    from netket.hilbert import SpinOrbitalFermions
    states, _ = hop_matrix(16, 8, edges())
    bits = ((states[:, None] >> np.arange(16)) & 1).astype(np.float64)
    # target: |psi|^2 = exp(-2 a D) with D = double occupancy; exact <D> by direct enumeration of overlaps
    a = 0.6; from math import comb
    D = np.arange(9); w = np.array([comb(8, d) * comb(8, 8 - d) for d in D], float) * np.exp(-2 * a * D); exact = (w * D).sum() / w.sum()
    apply = lambda v, x: -a * (x[..., :16] * x[..., 16:]).sum(-1).astype(jnp.float32) + 0j
    for ps in (0.0, 0.3, 1.0):
        if ps == 1.0: continue
        sa = make_sampler(hi, g, 1024, 48, ps); st = nk.sampler.MetropolisSampler.init_state(sa, apply, {}, 0)
        st = sa.reset(apply, {}, st); _, st = sa.sample(apply, {}, state=st, chain_length=30); s, st = sa.sample(apply, {}, state=st, chain_length=200)
        d = np.asarray((s[..., :16] * s[..., 16:]).sum(-1)).astype(float); cm = d.mean(1); err = cm.std() / np.sqrt(len(cm))
        assert (np.asarray(s).reshape(-1, 2, 16).sum(-1) == 8).all()
        print(f"ok sampler p_swap={ps}: <D>={d.mean():.4f}+-{err:.4f} exact {exact:.4f} acc {float(st.acceptance):.2f}"); assert abs(d.mean() - exact) < 4.5 * err

def test_against_ed(U=4.0):
    """NetKet's H acting on the independently computed ED vector must give E_loc = E_exact everywhere."""
    path = os.path.expanduser(f"~/hubbard_ed/psi_U{U:g}.npy")
    if not os.path.exists(path): print("skip ED test (no vector yet)"); return
    psi = np.load(path, mmap_mode="r"); E = json.load(open("exact_energies.json"))[f"{U:g}"]["E"]
    g, hi, ham = make_system(U); states, _ = hop_matrix(16, 8, edges()); pw = 1 << np.arange(16)
    look = lambda x: psi[np.searchsorted(states, np.asarray(x)[..., :16].astype(int) @ pw), np.searchsorted(states, np.asarray(x)[..., 16:].astype(int) @ pw)]
    x = np.asarray(hi.random_state(jax.random.key(5), 20000)); a = look(x); k = np.argsort(-abs(a))[:200]; x, a = x[k], a[k]
    xp, me = ham.get_conn_padded(x); e = (np.asarray(me) * look(xp)).sum(-1) / a
    print(f"ok NetKet H vs ED vector: E_loc {e.mean():.6f} spread {e.std():.1e}, exact {E:.6f}"); assert np.allclose(e, E, atol=5e-3)

def test_slogdet():
    from model import safe_slogdet
    a = jax.random.normal(jax.random.key(0), (4096, 16, 16), jnp.float32); s, l = safe_slogdet(a); s0, l0 = jnp.linalg.slogdet(a.astype(jnp.float64))
    assert (s == s0).all() and jnp.abs(l - l0).max() < 1e-2; assert safe_slogdet(jnp.zeros((1, 3, 3)))[0][0] == 0; print(f"ok slogdet f32, max err {float(jnp.abs(l-l0).max()):.1e}")

def test_initial_overlap():
    """Fidelity of the untrained state with the exact U=2 state, with and without the magic-angle rotation."""
    import model as M_
    path = os.path.expanduser("~/hubbard_ed/psi_U2.npy")
    if not os.path.exists(path): return
    psi = np.load(path, mmap_mode="r"); states, _ = hop_matrix(16, 8, edges()); pw = 1 << np.arange(16)
    g, hi, ham = make_system(2.); x = np.asarray(hi.random_state(jax.random.key(9), 65536)).astype(int)
    ex = psi[np.searchsorted(states, x[:, :16] @ pw), np.searchsorted(states, x[:, 16:] @ pw)].astype(np.float64)
    keep = M_.fermi_sea_orbitals; F = {}
    for name, cb in (("unrotated", 1.0), ("magic angle", 3 ** -0.5)):
        M_.fermi_sea_orbitals = lambda: keep(cb)
        m = BackflowNQS(symmetry="flip", n_det=1, dtype=jnp.float64); p = m.init(jax.random.key(0), x[:1])
        a = np.concatenate([np.exp(np.asarray(m.apply(p, c))).real for c in x.reshape(-1, 4096, 32)])
        F[name] = (a @ ex) ** 2 / ((a @ a) * (ex @ ex))
    M_.fermi_sea_orbitals = keep; print("ok initial fidelity with exact U=2 state (uniform-sampling estimate):", {k: round(float(v), 3) for k, v in F.items()})
    assert F["magic angle"] > F["unrotated"]

if __name__ == "__main__":
    for t in (test_graph, test_slogdet, test_initial_overlap, test_free_fermions, test_gradients, test_symmetry, test_sampler, test_against_ed): t()
    print("ALL PASS")
