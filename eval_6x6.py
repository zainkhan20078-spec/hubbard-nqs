"""Frozen-parameter measurements for train_6x6.py runs: fresh chains, new seed.

    ./w.sh python eval_6x6.py --run runs/hubbard_6x6_hf --n_final 262144 --n_snap 65536

Per final state: E/N, Var/N, double occupancy, C(r), spin and charge structure factors on all momenta, total spin
<S^2>, C4v characters, acceptance (mixed and hop-only), runtime, peak VRAM. Per training snapshot: E and Var only;
these span one to two orders of magnitude in variance and feed the weighted extrapolation (extrapolate()).
Errors come from the scatter of independent chain means. Resumable: finished entries in eval.json are kept.
"""
import os; os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")
import argparse, glob, json, time
import numpy as np
from train_6x6 import *
from model_6x6 import geometry, _disp


def chain_err(v): return float(v.std(ddof=1) / np.sqrt(len(v)))


def rhat(e):
    """Split-free Gelman-Rubin over chains (n_chain, n_step)."""
    n = e.shape[1]; W = e.var(1, ddof=1).mean(); return float(np.sqrt((n - 1) / n + e.mean(1).var(ddof=1) / W))


def parity(x, pm, N):
    """Fermionic reordering sign of a site permutation, vectorised over configurations."""
    sg = np.ones(len(x))
    for s in (0, 1):
        occ = np.argsort(1 - x[:, s * N:(s + 1) * N], 1, kind="stable")[:, :int(x[0, :N].sum())]; q = pm[occ]
        inv = sum((q[:, i:i + 1] > q[:, i + 1:]).sum(1) for i in range(q.shape[1])); sg *= (-1.0) ** inv
    return sg


def total_spin(T, x, N, n=256):
    """<S^2> from the local estimator |I| + sum_{i,j} psi(S+_i S-_j x)/psi(x)."""
    le, p, out = T.vs._le, T.vs.variables, []; ys, sg, own = [], [], []
    for b, c in enumerate(x[:n]):
        u, d = c[:N], c[N:]; I, J = np.flatnonzero((u == 0) & (d == 1)), np.flatnonzero((u == 1) & (d == 0)); out.append(float(len(I)))
        for i in I:
            for j in J:
                y = c.copy(); s = 1
                for a, k in ((j, 0), (j + N, 1), (i + N, 0), (i, 1)): s *= (-1) ** int(y[:a].sum()); y[a] = k
                ys.append(y); sg.append(s); own.append(b)
    l0 = np.asarray(le.logpsi(p, jnp.asarray(x[:n], jnp.int32))); l1 = np.asarray(le.logpsi(p, jnp.asarray(np.array(ys), jnp.int32))); own = np.array(own)
    v = np.array(out) + np.bincount(own, np.exp(l1 - l0[own]).real * np.array(sg), len(out)); return float(v.mean()), float(v.std() / len(v) ** .5)


def measure(T, U, n, full, n_chains=1024, seed=4242):
    a = T.a; N = a.L ** 2; t0 = time.time(); r = dict(U=U)
    if full:
        ps = a.p_swap; a.p_swap = 0.0; T.build(U, n_chains=256, seed=seed); T.vs.sample(chain_length=8); r["acc_hop_only"] = float(T.vs.sampler_state.acceptance); a.p_swap = ps
    T.build(U, n_chains=n_chains, seed=seed, burn=60)
    E, K, D, X = [], [], [], []; left = n
    while left > 0:                                                    # blocks of 65536 samples keep host and device memory small
        T.vs.n_samples = min(left, 65536); s = np.asarray(T.vs.sample()); C = s.shape[0]
        e, k, d = T.vs._le(T.vs.variables, s.reshape(-1, 2 * N), U); E.append(e.reshape(C, -1)); K.append(k.reshape(C, -1)); D.append(d.reshape(C, -1)); X.append(s); left -= T.vs.n_samples
    E, K, D = (np.concatenate(v, 1) for v in (E, K, D)); n = E.size
    # robust check: how much of the variance sits in rare outliers (nodes)?
    z = np.abs(E - np.median(E)); q = np.quantile(z, .999)
    r.update(n=n, E=float(E.mean()), err=chain_err(E.mean(1)), var=float(E.var()), var_err=chain_err(((E - E.mean()) ** 2).mean(1)), var_trim=float(E[z < q].var()), rhat=rhat(E),
             tau=float(max(0.0, (E.mean(1).var(ddof=1) * E.shape[1] / E.var() - 1) / 2)), kin=float(K.mean()), kin_err=chain_err(K.mean(1)), docc=float(D.mean() / N), docc_err=chain_err(D.mean(1) / N), acc=float(T.vs.sampler_state.acceptance))
    if full:
        disp = _disp(a.L).ravel(); XY = geometry(a.L)["XY"]; ph = np.exp(-2j * np.pi / a.L * (XY @ XY.T))
        cs, cc = np.zeros((C, N)), np.zeros((C, N))                    # per chain: sz-sz and n-n correlation
        for s in X:
            s = s.astype(np.float32); m, c = (s[..., :N] - s[..., N:]) / 2, s[..., :N] + s[..., N:]
            for v, o in ((m, cs), (c, cc)): o += np.array([np.bincount(disp, g.ravel(), N) for g in np.einsum("cti,ctj->cij", v, v)]) / N
        L_ = E.shape[1]; cs /= L_; cc = cc / L_ - (2 * a.ne / N) ** 2; f = lambda v: (v.mean(0).tolist(), (v.std(0, ddof=1) / C ** .5).tolist())
        r["spin_corr"], r["spin_corr_err"] = f(cs); r["charge_corr"], r["charge_corr_err"] = f(cc)     # <Sz_0 Sz_r>, <n_0 n_r> - n^2
        r["Sq"], r["Sq_err"] = f((cs @ ph).real); r["Nq"], r["Nq_err"] = f((cc @ ph).real)               # sum_r e^{iqr} C(r)
        x = np.concatenate([s[:, ::max(1, s.shape[1] // 8)].reshape(-1, 2 * N) for s in X])[:8192].astype(np.int32); r["S2"], r["S2_err"] = total_spin(T, x[::16], N)
        G = geometry(a.L); l0 = np.asarray(T.vs._le.logpsi(T.vs.variables, jnp.asarray(x))); r["pg"] = {}
        for i in range(1, 8):
            y = np.zeros_like(x); y[:, np.concatenate([G["pg"][i], G["pg"][i] + N])] = x
            v = np.exp(np.asarray(T.vs._le.logpsi(T.vs.variables, jnp.asarray(y))) - l0).real * parity(x, G["pg"][i], N); r["pg"].setdefault(G["pg_class"][i], []).append([float(v.mean()), float(v.std() / len(v) ** .5)])
    r.update(sec=time.time() - t0, vram=vram_gib(), n_params=n_params(T.vs.parameters)); return r


def extrapolate(pts):
    """Weighted straight-line fit E = E0 + s Var. Error bars are inflated by sqrt(chi2/dof) when the line does not
    describe the points; the spread over leave-one-out fits is reported as a systematic."""
    v, E, e = (np.array([p[k] for p in pts]) for k in ("var", "E", "err")); ev = np.array([p["var_err"] for p in pts])
    def fit(m, s=0.0):
        for _ in range(20):
            w = 1 / (e[m] ** 2 + (s * ev[m]) ** 2); A = np.stack([np.ones(m.sum()), v[m]], 1); C = np.linalg.inv(A.T * w @ A); c = C @ (A.T * w @ E[m]); s = c[1]
        return c, C, float((w * (E[m] - A @ c) ** 2).sum())
    al = np.ones(len(v), bool); c, C, chi = fit(al); dof = max(len(v) - 2, 1); infl = max(1.0, (chi / dof) ** .5); loo = []
    if len(v) > 3: loo = [float(fit(np.arange(len(v)) != i)[0][0]) for i in range(len(v))]
    return dict(E0=float(c[0]), err=float(C[0, 0] ** .5 * infl), slope=float(c[1]), chi2_dof=chi / dof, loo=loo, sys=float(np.ptp(loo) / 2) if loo else None, var_range=[float(v.min()), float(v.max())], n_points=len(v))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--run", default="runs/hubbard_6x6_hf"); p.add_argument("--n_final", type=int, default=262144); p.add_argument("--n_snap", type=int, default=65536); b = p.parse_args()
    a = parser().parse_args(["--out", b.run]); [setattr(a, k, v) for k, v in json.load(open(f"{b.run}/config.json")).items()]; a.out, a.init = b.run, ""
    fn = f"{b.run}/eval.json"; R = json.load(open(fn)) if os.path.exists(fn) else dict(final={}, snaps={}, extrap={})
    for st, U in zip(a.stages, a.Us):
        names = ([f"stage{st}_adam"] if os.path.exists(f"{b.run}/stage{st}_adam.json") else []) + sorted(os.path.basename(f)[:-5] for f in glob.glob(f"{b.run}/snap_{st}_*.json"))
        if not os.path.exists(f"{b.run}/stage{st}_sr.json"): continue
        for nm, full in [(f"stage{st}_sr", True)] + [(k, False) for k in names]:
            tab = R["final"] if full else R["snaps"]; key = f"{U:g}" if full else nm
            if key in tab: continue
            T = Trainer(a); T.load(nm); r = measure(T, U, b.n_final if full else b.n_snap, full); r.update(name=nm, stage=st, ref=REF.get((a.L, a.ne, U))); tab[key] = r
            json.dump(R, open(fn, "w"), indent=1); N = a.L ** 2
            print(f"{nm:14s} U={U:g} E/N={r['E']/N:.6f}({r['err']/N:.6f}) var/N={r['var']/N:.5f} D={r['docc']:.5f} Rhat={r['rhat']:.4f} acc={r['acc']:.2f}" + (f" rel={(r['E']-r['ref'])/abs(r['ref']):+.2e}" if r["ref"] else "") +
                  (f" S2={r['S2']:.4f}({r['S2_err']:.4f}) pg={ {k: round(float(np.mean([q[0] for q in v])), 3) for k, v in r['pg'].items()} }" if full else "") + f" {r['sec']:.0f}s", flush=True)
        pts = [R["final"][f"{U:g}"]] + [R["snaps"][k] for k in names]
        if len(pts) > 2: R["extrap"][f"{U:g}"] = x = extrapolate(pts); print(f"   extrapolation U={U:g}: E0/N={x['E0']/a.L**2:.6f}({x['err']/a.L**2:.6f}) sys {x['sys']}, chi2/dof={x['chi2_dof']:.1f}", flush=True)
        json.dump(R, open(fn, "w"), indent=1)
