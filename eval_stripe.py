"""Frozen-parameter measurements of train_stripe.py runs: fresh chains, new seed, >= 262,144 samples for the final states.

    ./w.sh python eval_stripe.py --run runs/stripe_8x4_cyl [--n_final 262144 --n_snap 65536 --only_U 8]

Final states: E, variance, D, <S^2>, n(x,y), full <n_i n_j> and <Sz_i Sz_j> matrices (errors from independent chains), S(q), N(q),
staggered spin correlation between columns (its sign change = antiphase wall; <Sz> itself is zero in a singlet), <Sz(x,y)> for pinned
runs, equal-time one-body matrix and singlet pair correlations on every pair of non-touching bonds:
  P(b',b) = <D+_b' D_b>,  D+_(ij) = (c+_i,up c+_j,dn + c+_j,up c+_i,dn) / sqrt2,   and its connected part P - (GG terms).
Resumable: finished entries in eval.json are kept, and a running measurement is saved after every 65536 samples."""
import os; os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")
import argparse, glob, hashlib
from train_stripe import *


def cerr(v): return v.std(0, ddof=1) / len(v) ** .5                      # v: (chains, ...)
def rhat(e): n = e.shape[1]; return float(np.sqrt((n - 1) / n + e.mean(1).var(ddof=1) / e.var(1, ddof=1).mean()))


class Mover:
    """psi(x')/psi(x) with sign for x' = c+_k,up c_i,up c+_l,dn c_j,dn x  (one-body moves: k = i or l = j)."""
    def __init__(s, le, p):
        s.le, s.p, N = le, p, le.N
        def run(p, x, lp0, b, i, k, j, l):
            def one(c):
                b, i, k, j, l = c; y = x[b]; r = jnp.arange(len(b)); cs = jnp.cumsum(y, 1)
                def btw(a, d): lo, hi = jnp.minimum(a, d), jnp.maximum(a, d); return jnp.where(lo == hi, 0, cs[r, hi] - y[r, hi] - cs[r, lo])
                n = btw(i, k) + btw(j + N, l + N); n0 = y; put = lambda y, a, d: y.at[r, a].set(jnp.where(a == d, n0[r, a], 0)).at[r, d].set(jnp.where(a == d, n0[r, d], 1)); y = put(put(y, i, k), j + N, l + N)   # a == d: that spin does not move
                return jnp.exp(le.apply(p, y) - lp0[b]).real * (1 - 2 * (n % 2))
            return jax.lax.map(one, (b, i, k, j, l))
        s.run = gentle.pieces('moves', jax.jit(run), 3)
    def __call__(s, x, lp0, q, block=128):
        m, c = len(q[0]), s.le.chunk; step = c * block; tot = -(-m // step) * step; z = [np.zeros(tot, np.int32) for _ in q]
        for a, v in zip(z, q): a[:m] = v
        return np.concatenate([np.asarray(s.run(s.p, x, lp0, *(a[t:t + step].reshape(-1, c) for a in z))).ravel() for t in range(0, tot, step)])[:m].astype(np.float64)


def off_diagonal(T, x, bins=32, max_terms=3e6):
    """One-body matrices G_s(k,i) = <c+_k c_i> and pair correlations, from configurations x (n, 2N); errors from `bins` groups."""
    N = T.N; le, p = T.vs._le, T.vs.variables; g = geometry(*T.geo); mv = Mover(le, p); e = g["edges"]; nb = len(e); x = x[:len(x) // bins * bins]
    E = np.concatenate([e, e[:, ::-1]]); bid = np.concatenate([np.arange(nb)] * 2); G = np.zeros((bins, 2, N, N)); P = np.zeros((bins, nb, nb)); per = len(x) // bins
    touch = np.array([[len(set(a) & set(b)) > 0 for b in e] for a in e])
    for t in range(bins):
        y = x[t * per:(t + 1) * per]; jx = jnp.asarray(y, jnp.int32); l0 = le.logpsi(p, jx); up, dn = y[:, :N].astype(bool), y[:, N:].astype(bool); one = np.zeros(N, int)
        for s, o in ((0, up), (1, dn)):
            b, i, k = np.nonzero(o[:, :, None] & ~o[:, None, :]); f = np.zeros_like(i); r = mv(jx, l0, (b, i, k, f, f)) if s == 0 else mv(jx, l0, (b, f, f, i, k))
            G[t, s] = np.bincount(k * N + i, r, N * N).reshape(N, N) / per + np.diag(o.mean(0))
        src = up[:, E[:, 0]] & dn[:, E[:, 1]]; dst = ~up[:, E[:, 0]] & ~dn[:, E[:, 1]]
        for lo in range(0, per, 32):
            b, u, v = np.nonzero(src[lo:lo + 32, :, None] & dst[lo:lo + 32, None, :] & ~touch[bid][:, bid][None]); b = b + lo
            r = mv(jx, l0, (b, E[u, 0], E[v, 0], E[u, 1], E[v, 1])); P[t] += np.bincount(bid[v] * nb + bid[u], r, nb * nb).reshape(nb, nb) / 2 / per
    P = (P + P.transpose(0, 2, 1)) / 2; Gm = (G + G.transpose(0, 1, 3, 2)) / 2
    def wick(G):
        a, b = e.T; U, D = G; return (U[np.ix_(a, a)] * D[np.ix_(b, b)] + U[np.ix_(b, a)] * D[np.ix_(a, b)] + U[np.ix_(a, b)] * D[np.ix_(b, a)] + U[np.ix_(b, b)] * D[np.ix_(a, a)]) / 2
    tot = Gm.sum(0); jk = np.array([(P.sum(0) - P[t]) / (bins - 1) - wick((tot - Gm[t]) / (bins - 1)) for t in range(bins)])   # jackknife
    C = P.mean(0) - wick(Gm.mean(0)); Ce = np.sqrt((bins - 1) * ((jk - jk.mean(0)) ** 2).mean(0)); return Gm.mean(0), P, C, Ce, jk, touch


def pair_profile(T, P, jk, touch):
    """Average over symmetry-equivalent bond pairs: rung-rung (vertical bonds) and rung-leg, against the column distance."""
    g = geometry(*T.geo); e = g["edges"]; xy = g["XY"]; dx = np.abs(xy[e[:, 0], 0] - xy[e[:, 1], 0]); vert = dx == 0; col = np.where(vert, xy[e[:, 0], 0], -1).astype(float); Lx = T.geo[0]; out = {}
    mid = (xy[e[:, 0], 0] + xy[e[:, 1], 0]) / 2; ok = ~touch
    for r in range(1, Lx if T.geo[2] else Lx // 2 + 1):
        d = np.abs(mid[:, None] - mid[None]); d = d if T.geo[2] else np.minimum(d, Lx - d); m = ok & vert[:, None] & vert[None] & (d == r)
        if not m.any(): continue
        a = P[:, m].mean(1); j = jk[:, m].mean(1); B = len(j)
        out[str(r)] = dict(vv=float(a.mean()), vv_err=float(cerr(a)), vv_conn=float(j.mean()), vv_conn_err=float(np.sqrt((B - 1) * j.var())), n=int(m.sum()))
        if r + .5 < Lx - 1 or not T.geo[2]:
            m = ok & vert[:, None] & ~vert[None] & (np.abs(d - (r + .5)) < 1e-9)
            if m.any(): a = P[:, m].mean(1); j = jk[:, m].mean(1); out[str(r)].update(vh=float(a.mean()), vh_err=float(cerr(a)), vh_conn=float(j.mean()), vh_conn_err=float(np.sqrt((B - 1) * j.var())), vh_r=r + .5)
    return out


def measure(T, U, n, full, n_chains=1024, seed=4242, n_pair=4096, batch=65536, part=None):
    N, t0, r = T.N, time.time(), dict(U=U); T.a.spin_pen_saved = T.a.spin_pen; E, K, D, X = [], [], [], []; left = n
    if gentle.REST: batch = min(batch, 16384)                                        # shorter sampling bursts
    while part and os.path.exists(f"{part}.{len(E)}.npz"):                          # batches saved before an interruption
        with np.load(f"{part}.{len(E)}.npz") as z: [v.append(z[k]) for v, k in zip((E, K, D, X), "EKDX")]
        left -= E[-1].size
    if E: print(f"resuming measurement: {n - left} of {n} samples already done", flush=True)
    r["restarts_at"] = [] if not E else [n - left]; T.build(U, n_chains=n_chains, seed=seed + 1000 * len(E), burn=60)   # fresh independent chains for the rest
    while left > 0:
        T.vs.n_samples = min(left, batch); s = np.asarray(T.vs.sample()); C = s.shape[0]
        e, k, d = T.vs._le(T.vs.variables, s.reshape(-1, 2 * N), U); E.append(e.reshape(C, -1)); K.append(k.reshape(C, -1)); D.append(d.reshape(C, -1)); X.append(s.astype(np.int8)); left -= T.vs.n_samples
        if part: np.savez(f"{part}.tmp.npz", E=E[-1], K=K[-1], D=D[-1], X=X[-1]); os.replace(f"{part}.tmp.npz", f"{part}.{len(E) - 1}.npz")
    E, K, D = (np.concatenate(v, 1) for v in (E, K, D)); C = len(E); z = np.abs(E - np.median(E)); f = lambda v: (v.mean(0).tolist(), cerr(v).tolist())
    r.update(n=E.size, E=float(E.mean()), err=float(cerr(E.mean(1))), var=float(E.var()), var_err=float(cerr(((E - E.mean()) ** 2).mean(1))), var_trim=float(E[z < np.quantile(z, .999)].var()), rhat=rhat(E),
             kin=float(K.mean()), docc=float(D.mean() / N), docc_err=float(cerr(D.mean(1) / N)), acc=float(T.vs.sampler_state.acceptance))
    if full:
        g = geometry(*T.geo); Lx, Ly = T.geo[:2]; n1, sz = np.zeros((C, N)), np.zeros((C, N)); cc, cs = np.zeros((C, N, N)), np.zeros((C, N, N)); L_ = E.shape[1]
        for s in X:
            s = s.astype(np.float32); m, q = (s[..., :N] - s[..., N:]) / 2, s[..., :N] + s[..., N:]; n1 += q.sum(1) / L_; sz += m.sum(1) / L_; cc += np.einsum("cti,ctj->cij", q, q, optimize=True) / L_; cs += np.einsum("cti,ctj->cij", m, m, optimize=True) / L_
        r["n"], r["n_err"] = f(n1); r["sz"], r["sz_err"] = f(sz); hx = 1 - n1.reshape(C, Lx, Ly).mean(2); r["hole_x"], r["hole_x_err"] = f(hx)
        nm = n1.mean(0); conn = cc - np.outer(nm, nm); r["NN_conn"], r["NN_conn_err"] = f(conn); r["SzSz"], r["SzSz_err"] = f(cs)
        eta = g["eta"]; st = (cs * np.outer(eta, eta)).reshape(C, Lx, Ly, Lx, Ly).mean((2, 4)); r["stag_col"], r["stag_col_err"] = f(st)          # M(x0,x): staggered column-column spin correlation
        kx, ky = np.arange(Lx) * 2 * np.pi / Lx, np.arange(Ly) * 2 * np.pi / Ly; ph = np.exp(1j * (np.repeat(kx, Ly)[:, None] * g["XY"][:, 0] + np.tile(ky, Lx)[:, None] * g["XY"][:, 1]))
        sq = lambda M: np.einsum("qi,cij,qj->cq", ph, M, ph.conj(), optimize=True).real / N
        r["Sq"], r["Sq_err"] = f(sq(cs)); r["Nq"], r["Nq_err"] = f(sq(conn)); dn = nm - nm.mean(); r["Nq_static"] = (np.abs(ph @ dn) ** 2 / N).tolist()                                                # static density wave on top of fluctuations
        x = np.concatenate([s[:, ::max(1, s.shape[1] // 4)] for s in X], 1); x = x.transpose(1, 0, 2).reshape(-1, 2 * N); q = x[:4096].astype(np.int32); s2 = T.vs._le.spin2(T.vs.variables, q); r["S2"], r["S2_err"] = float(s2.mean()), float(s2.std() / len(s2) ** .5)
        G, P, Cn, Ce, jk, touch = off_diagonal(T, x[:n_pair]); r["G_up"], r["G_dn"] = G[0].tolist(), G[1].tolist(); r["pair"] = pair_profile(T, P, jk, touch); r["pair_samples"] = int(min(len(x), n_pair))
    r.update(sec=time.time() - t0, vram=vram_gib(), n_params=n_params(T.vs.parameters)); return r


def extrapolate(pts):
    """Weighted line E = E0 + s Var; error inflated by sqrt(chi2/dof); leave-one-out spread as systematic."""
    v, E, e, ev = (np.array([p[k] for p in pts]) for k in ("var", "E", "err", "var_err"))
    def fit(m, s=0.0):
        for _ in range(20): w = 1 / (e[m] ** 2 + (s * ev[m]) ** 2); A = np.stack([np.ones(m.sum()), v[m]], 1); C = np.linalg.inv(A.T * w @ A); c = C @ (A.T * w @ E[m]); s = c[1]
        return c, C, float((w * (E[m] - A @ c) ** 2).sum())
    c, C, chi = fit(np.ones(len(v), bool)); dof = max(len(v) - 2, 1); loo = [float(fit(np.arange(len(v)) != i)[0][0]) for i in range(len(v))] if len(v) > 3 else []
    return dict(E0=float(c[0]), err=float(C[0, 0] ** .5 * max(1, (chi / dof) ** .5)), slope=float(c[1]), chi2_dof=chi / dof, loo=loo, sys=float(np.ptp(loo) / 2) if loo else None, n_points=len(v))


def load_run(run):
    a = parser().parse_args(["--out", run]); [setattr(a, k, v) for k, v in json.load(open(f"{run}/config.json")).items()]; a.out, a.init = run, ""; return a


if __name__ == "__main__":
    p = argparse.ArgumentParser(); A = p.add_argument; A("--run", default="runs/stripe_8x4_cyl"); A("--n_final", type=int, default=262144); A("--n_snap", type=int, default=16384); A("--only_U", type=float, default=0); A("--no_snaps", action="store_true"); b = p.parse_args()
    a = load_run(b.run); fn = f"{b.run}/eval.json"; R = json.load(open(fn)) if os.path.exists(fn) else dict(final={}, snaps={}, extrap={}); N = a.Lx * a.Ly
    for st, U in reversed(list(zip(a.stages, a.Us))):                                # hardest coupling first: that is the result everything else waits for
        if not os.path.exists(f"{b.run}/stage{st}_sr.json") or (b.only_U and U != b.only_U): continue
        names = [] if b.no_snaps else sorted(os.path.basename(f)[:-5] for f in glob.glob(f"{b.run}/snap_{st}_*.json"))
        for nm, full in [(f"stage{st}_sr", True)] + [(k, False) for k in names]:
            tab, key = (R["final"], f"{U:g}") if full else (R["snaps"], nm)
            if key in tab: continue
            nn = b.n_final if full else b.n_snap; h = hashlib.sha1(open(f"{b.run}/{nm}.msgpack", "rb").read()).hexdigest()[:8]; part = f"{b.run}/part_{nm}_{nn}_{h}"   # tied to these exact weights
            T = Trainer(a); T.load(nm); r = measure(T, U, nn, full, part=part); r.update(name=nm, stage=st, ref=REF.get((a.Lx, a.Ly, a.pbc, a.ne, U))); tab[key] = r; json.dump(R, open(fn + ".tmp", "w")); os.replace(fn + ".tmp", fn); [os.remove(f) for f in glob.glob(f"{part}.*npz")]
            print(f"{nm:12s} U={U:g} E/N={r['E']/N:.6f}({r['err']/N:.6f}) var/N={r['var']/N:.5f} D={r['docc']:.5f} Rhat={r['rhat']:.4f}" + (f" rel={(r['E']-r['ref'])/abs(r['ref']):+.2e}" if r["ref"] and not a.pin else "") + (f" S2={r['S2']:.4f}({r['S2_err']:.4f}) hole(x)={np.round(r['hole_x'], 4).tolist()}" if full else "") + f" {r['sec']:.0f}s", flush=True)
        pts = [R["final"][f"{U:g}"]] + [R["snaps"][k] for k in names]
        if len(pts) > 2: R["extrap"][f"{U:g}"] = x = extrapolate(pts); print(f"   extrapolation U={U:g}: E0/N={x['E0']/N:.6f}({x['err']/N:.6f}) chi2/dof={x['chi2_dof']:.1f}", flush=True)
        json.dump(R, open(fn, "w"))
