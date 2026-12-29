"""Pair correlations of the 4x4 network state and of the exact ground state from the full tables, no sampling. Also: fidelity, energy, and the true
statistical spread of the sampling estimator for the rung-rung r=1 value (is its variance finite in practice, do the quoted errors make sense?)."""
import json, time, numpy as np, scipy.sparse as sp
from exact_diag import hop_matrix, lanczos, scale, dot
from model_stripe import geometry
g = geometry(4, 4, True); e = np.array(g["edges"]); xy = g["XY"]; N = 16; t0 = time.time()
st, K = hop_matrix(N, 7, [tuple(map(int, q)) for q in e]); E, A_, B_, c = lanczos(K, st, 8.0, kmax=400); px = lanczos(K, st, 8.0, coeffs=c); scale(1 / np.sqrt(dot(px, px)), px); px = np.asarray(px)
st = np.asarray(st, np.int64); assert (np.diff(st) > 0).all(); pn = np.load("runs/psi_net_4x4.npy").astype(np.float64); pn /= np.sqrt((pn ** 2).sum()); print("E exact", E, "overlap |<exact|net>|^2", float((px * pn).sum() ** 2), "s", round(time.time() - t0), flush=True)
s6 = np.array([m for m in range(1 << N) if bin(m).count("1") == 6], np.int64)
def ann(i):
    m = np.flatnonzero((st >> i) & 1); sg = 1. - 2. * np.array([bin(int(s) & ((1 << i) - 1)).count("1") % 2 for s in st[m]]); return sp.csr_matrix((sg, (np.searchsorted(s6, st[m] ^ (1 << i)), m)), shape=(len(s6), len(st)))
A = [ann(i) for i in range(N)]; vert = xy[e[:, 0], 0] == xy[e[:, 1], 0]; mid = (xy[e[:, 0], 0] + xy[e[:, 1], 0]) / 2; ref = [b for b in range(len(e)) if vert[b] and set(xy[e[b], 1]) == {0, 1}]
def analyse(psi, name):
    f0 = lambda a, b: (A[b] @ (A[a] @ psi).T).T; phi = lambda i, j: (f0(i, j) + f0(j, i)) / 2 ** .5
    def gm(M): r = M @ M.T; q = [A[i] @ r for i in range(N)]; return np.array([[float((A[k].multiply(q[i])).sum()) for i in range(N)] for k in range(N)])
    U, D = gm(psi), gm(psi.T); kin = -2 * sum(U[a, b] + D[a, b] for a, b in e); docc = sum(((psi ** 2)[np.ix_((st >> i) & 1 == 1, (st >> i) & 1 == 1)]).sum() for i in range(N)); print(name, "kinetic", round(kin, 5), "E", round(kin + 8 * docc, 5), "D/N", round(docc / N, 5), flush=True)
    wick = lambda p, q: (U[p[0], q[0]] * D[p[1], q[1]] + U[p[1], q[0]] * D[p[0], q[1]] + U[p[0], q[1]] * D[p[1], q[0]] + U[p[1], q[1]] * D[p[0], q[0]]) / 2
    F = {b: phi(*e[b]) for b in ref}; acc = {}
    for bp in range(len(e)):
        f = phi(*e[bp])
        for b in ref:
            if set(e[b]) & set(e[bp]): continue
            val = float(np.vdot(f, F[b])); acc.setdefault(f"{'vv' if vert[bp] else 'vh'}_{abs(mid[b] - mid[bp]):g}", []).append((val, val - wick(e[bp], e[b])))
    r = {k: dict(P=float(np.mean([a for a, _ in q])), conn=float(np.mean([c for _, c in q])), n=len(q)) for k, q in sorted(acc.items())}
    for k, q in r.items(): print(f"  {k:7s} P {q['P'] * 1e3:8.4f}  connected {q['conn'] * 1e3:8.4f}", flush=True)
    return dict(kin=kin, E=kin + 8 * docc, docc=docc / N, pairs=r)
out = dict(overlap2=float((px * pn).sum() ** 2), net=analyse(pn, "network"), exact=analyse(px, "exact")); json.dump(out, open("runs/enum_pairs_4x4.json", "w"), indent=1)
S = json.load(open("runs/val_pairs_4x4/pair_more.json"))["pair"]
for k, q in out["net"]["pairs"].items():
    kd, d = k.split("_"); r = str(int(float(d)))
    if r in S and float(d) >= 1 and kd in S[r]:
        for key, a in (("", "P"), ("_conn", "conn")): m, s = S[r][kd + key] * 1e3, S[r][kd + key + "_err"] * 1e3; print(f"sampled {k}{key} {m:.3f}+-{s:.3f}  network without sampling {q[a] * 1e3:.3f}  z {(m - q[a] * 1e3) / s:+.2f}")
print("ENUM PAIRS DONE", round(time.time() - t0), "s")
