"""Pair-move code against operator algebra, with NO sampling noise: 3x4 open cylinder, 3 up + 3 down, network with random parameters,
all 48,400 configurations summed with weight |psi|^2. Exact side: annihilation operators acting on the tabulated wavefunction."""
import sys, types; sys.argv = sys.argv[:1]
from itertools import combinations
import scipy.sparse as sp
import eval_stripe as ev, pair_stripe as ps
from eval_stripe import *
from model_stripe import StripeNQS, LocalEnergy, geometry
geo, ne, N = (3, 4, True), 3, 12; g = geometry(*geo); e = np.array(g["edges"]); xy = g["XY"]
occ = np.array([np.isin(np.arange(N), c) for c in combinations(range(N), ne)], np.int8); bits = (occ * (1 << np.arange(N))).sum(1); order = np.argsort(bits); occ, bits = occ[order], bits[order]; M = len(occ)
x = np.concatenate([np.repeat(occ, M, 0), np.tile(occ, (M, 1))], 1).astype(np.int8)                         # all configurations, index = up * M + down
m = StripeNQS(Lx=3, Ly=4, open_x=True, ne=ne, features=8, blocks=1, n_det=2, gen=True); v = m.init(jax.random.PRNGKey(0), jnp.asarray(x[:2]))
k = [jax.random.PRNGKey(1)]
def noise(q): k[0], z = jax.random.split(k[0]); return q + .15 * jax.random.normal(z, q.shape, q.dtype)
v = jax.tree.map(noise, v); le = LocalEnergy(geo, m.apply, 16); l = np.asarray(jax.jit(lambda y: jax.lax.map(lambda z: m.apply(v, z), y))(jnp.asarray(x.reshape(-1, 400, 2 * N)))).ravel()
amp = np.exp(l.real - l.real.max()) * np.where(np.abs(np.exp(1j * l.imag).real + 1) < .5, -1., 1.); psi = amp.reshape(M, M); psi = psi / np.sqrt((psi ** 2).sum()); w = (psi ** 2).ravel(); shift = l.real.max() + .5 * np.log((amp ** 2).sum())
print("configurations", len(x), "norm", w.sum(), "zeros", int((w < 1e-20).sum()), flush=True)
# ---- exact side
s1 = np.sort([sum(1 << i for i in c) for c in combinations(range(N), ne - 1)])
def ann(i): q = np.flatnonzero((bits >> i) & 1); sg = 1. - 2. * np.array([bin(int(b) & ((1 << i) - 1)).count("1") % 2 for b in bits[q]]); return sp.csr_matrix((sg, (np.searchsorted(s1, bits[q] ^ (1 << i)), q)), shape=(len(s1), M))
A = [ann(i) for i in range(N)]; U_ = np.array([(A[i] @ psi).ravel() for i in range(N)]); D_ = np.array([(A[i] @ psi.T).ravel() for i in range(N)]); Gx = np.array([U_ @ U_.T, D_ @ D_.T])
f = lambda a, b: A[b] @ (A[a] @ psi).T; F = np.array([((f(i, j) + f(j, i)) / 2 ** .5).ravel() for i, j in e]); Px = F @ F.T; Px = (Px + Px.T) / 2
# ---- the measuring code, every configuration once, weighted with |psi|^2
def run(cls):
    base = cls(le, v)
    def mv(jx, l0, q): return base(jx, l0, q) * (np.exp(2 * (np.asarray(l0).real - shift)) * len(x))[q[0]]
    T = types.SimpleNamespace(N=N, geo=geo, vs=types.SimpleNamespace(_le=le, variables=v), _mv=mv)
    G, P = ps.raw(T, x[np.random.default_rng(3).permutation(len(x))].astype(np.int32), bins=1); G = G[0]; P = P[0]; o = (w[:, None] * x).sum(0)
    for s in (0, 1): np.fill_diagonal(G[s], o[s * N:(s + 1) * N])
    vert = xy[e[:, 0], 0] == xy[e[:, 1], 0]; return (G + G.transpose(0, 2, 1)) / 2, ps.symmetrise(P[None], vert)[0], vert
G, P, vert = run(ev.Mover); touch = np.array([[len(set(a) & set(b)) > 0 for b in e] for a in e]); ok = ~touch & (vert[:, None] | vert[None])
print(f"one-body: largest {np.abs(Gx).max():.3f}, largest error {np.abs(G - Gx).max():.1e}"); print(f"pairs: largest {np.abs(Px[ok]).max():.4f}, largest error {np.abs(P - Px)[ok].max():.1e}")
hop = sum(-2 * (q[a, b]) for q in G for a, b in e); kin = (w * np.asarray(le(v, x.astype(np.int32), 8.0)[1])).sum(); print("kinetic energy: from the matrix", round(hop, 5), " from the energy code", round(kin, 5))
good = np.abs(G - Gx).max() < 2e-4 and np.abs(P - Px)[ok].max() < 2e-4 and abs(hop - kin) < 2e-3; print("ALL OK" if good else "FAIL")
