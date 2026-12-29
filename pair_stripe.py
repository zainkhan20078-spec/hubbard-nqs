"""Pair correlations with many more configurations than eval_stripe.py (4096 each).

    ./w.sh python pair_stripe.py --hours 3 --runs runs/a runs/b ...

Frozen U=8 states (stageC_sr). Same estimator as eval_stripe.off_diagonal, but the removed pair always sits on a vertical bond (rung):
rung-rung is complete, rung-leg uses one of its two equivalent orderings, for about half the cost.
The runs take turns, one batch of 4096 configurations each, until the summed batch time reaches --hours: the amount of data is fixed by
time, never by looking at the result. Every batch is saved; after an interruption fresh chains with a new seed continue."""
import os; os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")
import argparse, glob, hashlib, sys
from eval_stripe import *


def raw(T, x, bins=4, one_body=True):
    """Per-bin one-body matrices G (bins,2,N,N) and P[b',b] with b vertical (zero otherwise)."""
    N = T.N; le, p = T.vs._le, T.vs.variables; g = geometry(*T.geo); T.__dict__.setdefault("_mv", None); mv = T._mv = T._mv or Mover(le, p)
    e = g["edges"]; nb = len(e); vert = g["XY"][e[:, 0], 0] == g["XY"][e[:, 1], 0]; per = len(x) // bins
    E = np.concatenate([e, e[:, ::-1]]); bid = np.concatenate([np.arange(nb)] * 2); G = np.zeros((bins, 2, N, N)); P = np.zeros((bins, nb, nb))
    touch = np.array([[len(set(a) & set(b)) > 0 for b in e] for a in e]); allow = (~touch & vert[:, None])[bid][:, bid]
    for t in range(bins):
        y = x[t * per:(t + 1) * per]; jx = jnp.asarray(y, jnp.int32); l0 = le.logpsi(p, jx); up, dn = y[:, :N].astype(bool), y[:, N:].astype(bool)
        for s, o in ((0, up), (1, dn)) if one_body else ():
            b, i, k = np.nonzero(o[:, :, None] & ~o[:, None, :]); f = np.zeros_like(i); r = mv(jx, l0, (b, i, k, f, f)) if s == 0 else mv(jx, l0, (b, f, f, i, k))
            G[t, s] = np.bincount(k * N + i, r, N * N).reshape(N, N) / per + np.diag(o.mean(0))
        src = up[:, E[:, 0]] & dn[:, E[:, 1]]; dst = ~up[:, E[:, 0]] & ~dn[:, E[:, 1]]
        for lo in range(0, per, 32):
            b, u, v = np.nonzero(src[lo:lo + 32, :, None] & dst[lo:lo + 32, None, :] & allow[None]); b = b + lo
            r = mv(jx, l0, (b, E[u, 0], E[v, 0], E[u, 1], E[v, 1])); P[t] += np.bincount(bid[v] * nb + bid[u], r, nb * nb).reshape(nb, nb) / 2 / per
    return G, P


def symmetrise(P, vert):
    """rung-rung: average of both orderings; rung-leg: the measured ordering, copied to the other one."""
    vv = vert[:, None] & vert[None]; Pt = P.transpose(0, 2, 1); return np.where(vv, (P + Pt) / 2, P + Pt)


def combine(T, G, P, wt):
    """Profiles with jackknife errors over all bins; also from each half of the pair data, as a consistency check.
    wt: 1 for bins with a valid one-body matrix, 0 for bins without one, or from before the fix of 29 Dec (their pair data are right)."""
    g = geometry(*T.geo); e = g["edges"]; vert = g["XY"][e[:, 0], 0] == g["XY"][e[:, 1], 0]; touch = np.array([[len(set(a) & set(b)) > 0 for b in e] for a in e]); P = symmetrise(P, vert); Gm = (G + G.transpose(0, 1, 3, 2)) / 2; a, b = e.T
    def wick(G): U, D = G; return (U[np.ix_(a, a)] * D[np.ix_(b, b)] + U[np.ix_(b, a)] * D[np.ix_(a, b)] + U[np.ix_(a, b)] * D[np.ix_(b, a)] + U[np.ix_(b, b)] * D[np.ix_(a, a)]) / 2
    W, tg = wt.sum(), (Gm * wt[:, None, None, None]).sum(0); g_all = tg / W; kin = -2 * float(sum(q[a, b].sum() for q in g_all))
    def prof(P, Gt): B = len(P); tp = P.sum(0); return pair_profile(T, P, np.array([(tp - P[t]) / (B - 1) - wick(Gt[t]) for t in range(B)]), touch)
    loo = [(tg - wt[t] * Gm[t]) / (W - wt[t]) for t in range(len(P))]; h = len(P) // 2; return prof(P, loo), [prof(P[:h], [g_all] * h), prof(P[h:], [g_all] * (len(P) - h))] if h > 3 else [], kin


def main(argv=None):
    q = argparse.ArgumentParser(); A = q.add_argument; A("--runs", nargs="+"); A("--hours", type=float, default=3.0); A("--n", type=int, default=4096); A("--chains", type=int, default=1024); b = q.parse_args(argv)
    S = []
    for run in b.runs:
        if not os.path.exists(f"{run}/stageC_sr.msgpack"): print(f"{run}: no trained U=8 state, skipped", flush=True); continue
        S.append(dict(run=run, tag=f"{run}/pairs_" + hashlib.sha1(open(f"{run}/stageC_sr.msgpack", "rb").read()).hexdigest()[:8]))
    files = lambda s: sorted(glob.glob(f"{s['tag']}.[0-9]*.npz")); spent = lambda: sum(float(np.load(f)["sec"]) for s in S for f in files(s))
    while spent() < b.hours * 3600:
        s = min(S, key=lambda s: len(files(s))); k = len(files(s)); t0 = time.time()
        if "T" not in s: a = load_run(s["run"]); s["T"] = T = Trainer(a); T.load("stageC_sr"); T.build(8.0, n_chains=b.chains, seed=90210 + 1000 * k, burn=60)
        else:
            for _ in range(3): s["T"].vs.sample()                                       # decorrelate from this run's previous batch
        T = s["T"]; T.vs.n_samples = b.n; x = np.asarray(T.vs.sample()); x = x.transpose(1, 0, 2).reshape(-1, 2 * T.N).astype(np.int8)
        first = not any("gver" in np.load(f).files for f in files(s))                  # the one-body matrix is needed once per run, it is more than half of the cost
        G, P = raw(T, x, one_body=first); np.savez(f"{s['tag']}.tmp.npz", G=G, P=P, n=len(x), sec=time.time() - t0, **(dict(gver=2) if first else {})); os.replace(f"{s['tag']}.tmp.npz", f"{s['tag']}.{k:04d}.npz")
        print(f"{time.strftime('%F %T')} {s['run']} batch {k} {time.time() - t0:.0f}s total {spent() / 3600:.2f} h vram {vram_gib():.2f}", flush=True)
    for s in S:
        Z = [np.load(f) for f in files(s)]
        if not Z: continue
        T = s.get("T") or Trainer(load_run(s["run"])); wt = np.concatenate([np.full(len(z["P"]), float("gver" in z.files)) for z in Z]); pr, hv, kG = combine(T, np.concatenate([z["G"] for z in Z]), np.concatenate([z["P"] for z in Z]), wt); k0 = json.load(open(f"{s['run']}/eval.json"))["final"] if os.path.exists(f"{s['run']}/eval.json") else {}; k0 = k0.get("8", {}).get("kin"); n = int(sum(int(z["n"]) for z in Z))
        json.dump(dict(U=8.0, pair_samples=n, batches=len(Z), pair=pr, halves=hv, kin_from_G=kG, kin_measured=k0, bins_with_G=int(wt.sum())), open(f"{s['run']}/pair_more.json.tmp", "w")); os.replace(f"{s['run']}/pair_more.json.tmp", f"{s['run']}/pair_more.json")
        print(f"{s['run']} n={n} vv_conn e-3 " + " ".join(f"{v['vv_conn'] * 1e3:.2f}({v['vv_conn_err'] * 1e3:.2f})" for v in pr.values()) + "  vh_conn e-3 " + " ".join(f"{v['vh_conn'] * 1e3:.2f}({v['vh_conn_err'] * 1e3:.2f})" for v in pr.values() if "vh_conn" in v), flush=True)
        print(f"   check: kinetic energy from the one-body matrix {kG:.3f}, measured {k0}", flush=True)
    print("PAIRS DONE", flush=True)


if __name__ == "__main__": main()
