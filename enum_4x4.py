"""psi of the trained 4x4 network for EVERY (7,7) configuration (130.9 million), to get its pair correlations without sampling.
Only one representative per y-shift orbit of the up electrons is evaluated; the rest follows from the built-in symmetry (checked on random configurations)."""
import sys; from itertools import combinations
lim = int(sys.argv[1]) if len(sys.argv) > 1 else 0; sys.argv = sys.argv[:1]
from eval_stripe import *
T = Trainer(load_run("runs/val_pairs_4x4")); T.load("stageC_sr"); T.build(8.0, n_chains=64, seed=1, burn=1); le, v, N, ne = T.vs._le, T.vs.variables, 16, 7
occ = np.array([np.isin(np.arange(N), c) for c in combinations(range(N), ne)], np.int8); bits = (occ.astype(np.int64) << np.arange(N)).sum(1); o = np.argsort(bits); occ, bits = occ[o], bits[o]; M = len(occ)
ty = np.array([(i // 4) * 4 + (i + 1) % 4 for i in range(N)])                                    # site i -> i shifted by one along y
def shift(c):                                                                                    # occupied sites -> (shifted sites sorted, sign of the sorting)
    q = ty[c]; inv = np.zeros(len(q), int)
    for a in range(ne):
        for b in range(a + 1, ne): inv += q[:, a] > q[:, b]
    return np.sort(q, 1), 1 - 2 * (inv % 2)
S0 = np.array([np.flatnonzero(r) for r in occ]); q, s1 = shift(S0); im = np.searchsorted(bits, (1 << q).sum(1)); rep = np.full(M, -1); orb = []
for i in range(M):
    if rep[i] >= 0: continue
    j = i
    while rep[j] < 0: rep[j] = i; j = im[j]
    orb.append(i)
print("up configurations", M, "representatives", len(orb), "evaluations", len(orb) * M, flush=True); psi = np.zeros((M, M), np.float32); t0 = time.time(); step = 24; scale = None
for k in range(0, len(orb), step):
    r = orb[k:k + step]; x = np.concatenate([np.repeat(occ[r], M, 0), np.tile(occ, (len(r), 1))], 1); l = np.asarray(le.logpsi(v, jnp.asarray(x, jnp.int32)))
    if scale is None: scale = l.real.max() + 2
    psi[r] = (np.exp(l.real - scale) * np.where(np.cos(l.imag) < 0, -1, 1)).reshape(len(r), M)
    if k // step % 10 == 0: print(k, f"{time.time() - t0:.0f} s, expected total {(time.time() - t0) / (k + step) * len(orb) / 60:.1f} min", flush=True)
    if lim and k >= lim: sys.exit()
chi = np.cos(np.pi * T.a.ky / 2).round()                                                          # psi(shifted) = chi * sign * psi, tested below
for i in orb:
    j = i
    for _ in range(3):
        n = im[j]
        if n == i: break
        psi[n, im] = chi * s1[j] * s1 * psi[j]; j = n
g = np.random.default_rng(0); a, b = g.integers(0, M, 4000), g.integers(0, M, 4000); l = np.asarray(le.logpsi(v, jnp.asarray(np.concatenate([occ[a], occ[b]], 1), jnp.int32))); d = np.exp(l.real - scale) * np.where(np.cos(l.imag) < 0, -1, 1)
print("check on 4000 random configurations: largest |psi|", np.abs(d).max(), "largest difference", np.abs(d - psi[a, b]).max(), "chi", chi, flush=True); np.save("runs/psi_net_4x4.npy", psi); print("norm", float((psi.astype(np.float64) ** 2).sum()), "ENUM DONE", round(time.time() - t0), "s")
