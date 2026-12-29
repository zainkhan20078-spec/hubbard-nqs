"""High-statistics remeasurement of the three frozen stage checkpoints with an independent seed (precise.json)."""
import os; os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")
import sys, time
from train_curriculum import *
from exact_diag import hop_matrix, edges
run, n = "runs/main", 2**19
a = parser().parse_args(["--out", run]); [setattr(a, k, v) for k, v in json.load(open(f"{run}/config.json")).items()]
a.n_chains, a.seed = 1024, 12345
states, _ = hop_matrix(16, 8, edges()); pw = 1 << np.arange(16); out = {}
XY = np.array([(x, y) for x in range(4) for y in range(4)])
disp = np.array([[((q[0]-p[0]) % 4) * 4 + (q[1]-p[1]) % 4 for q in XY] for p in XY])
for st, U in (("A", 2.), ("B", 4.), ("C", 8.)):
    t = time.time(); T = Trainer(a); T.load(f"stage{st}_sr"); ps = T.cfg["p_swap"]
    T.cfg["p_swap"] = 0.0; T.build(U); T.vs.sample(chain_length=64); hop = float(T.vs.sampler_state.acceptance); T.cfg["p_swap"] = ps
    T.build(U); vs = T.vs; vs.n_samples = n; vs.sample(n_discard_per_chain=60); s = vs.expect(T.ham); E, var = float(s.mean.real), float(s.variance.real); X = EXACT[U]
    x = np.asarray(vs.samples).astype(int); f = x.reshape(-1, 32); psi = np.load(os.path.expanduser(f"~/hubbard_ed/psi_U{U:g}.npy"), mmap_mode="r")
    ex = np.asarray(psi[np.searchsorted(states, f[:, :16] @ pw), np.searchsorted(states, f[:, 16:] @ pw)]).astype(np.float64)
    lp = np.concatenate([np.asarray(vs.log_value(jnp.asarray(c))) for c in np.array_split(f, 64)]); r = (ex * np.exp(-(lp.real - lp.real.max())) * np.cos(lp.imag)).reshape(x.shape[:2])
    F = lambda q: q.mean() ** 2 / (q ** 2).mean(); rng = np.random.default_rng(0); fe = np.std([F(r[rng.integers(0, len(r), len(r))]) for _ in range(200)])
    d = x[..., :16] * x[..., 16:]; dm = d.mean((1, 2)); sz = (x[..., :16] - x[..., 16:]).reshape(-1, 16) / 2.0
    c = np.bincount(disp.ravel(), (sz.T @ sz / len(sz)).ravel(), 16) / 16
    P = np.asarray(psi).astype(np.float64) ** 2; b = ((states[:, None] >> np.arange(16)) & 1).astype(float); pu, pd = P.sum(1), P.sum(0)
    nn = b.T @ (b * pu[:, None]) + b.T @ (b * pd[:, None]); ud = b.T @ (P @ b); cx = np.bincount(disp.ravel(), ((nn - ud - ud.T) / 4).ravel(), 16) / 16; del P
    out[st] = dict(U=U, E=E, err=float(s.error_of_mean), var=var, rhat=float(s.R_hat), n=int(vs.n_samples), exact=X, rel=(E-X)/abs(X), rel_err=float(s.error_of_mean)/abs(X), acc=float(vs.sampler_state.acceptance), acc_hop_only=hop,
                   F=float(F(r)), F_err=float(fe), docc=float(dm.mean()), docc_err=float(dm.std()/len(dm)**.5), docc_exact=float(np.trace(ud)/16), corr=c.tolist(), corr_exact=cx.tolist(),
                   bound=float(np.sqrt((1-F(r)) * (var + (E-X)**2))), sec=time.time()-t)
    print(st, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in out[st].items() if 'corr' not in k}, 'max corr diff', float(np.abs(c-cx).max()), flush=True)
json.dump(out, open("precise.json", "w"), indent=1)
