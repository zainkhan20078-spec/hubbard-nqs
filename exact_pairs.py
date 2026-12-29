"""Exact pair correlations of the 4x4 cylinder, (7,7), U=8: P(b',b) = <D+_b' D_b>, D_(ij) = (c_j,dn c_i,up + c_i,dn c_j,up)/sqrt2, and the connected part.
b runs over the rungs at y=0 (translation along y gives the rest), b' over all bonds that do not touch b. Independent of the sampling code."""
import json, time
import numpy as np, scipy.sparse as sp
from exact_diag import hop_matrix, lanczos, scale, dot
from model_stripe import geometry
g = geometry(4, 4, True); e = np.array(g["edges"]); xy = g["XY"]; N = 16; t0 = time.time()
st, K = hop_matrix(N, 7, [tuple(map(int, q)) for q in e]); E, A_, B_, c = lanczos(K, st, 8.0, kmax=400); psi = lanczos(K, st, 8.0, coeffs=c); scale(1 / np.sqrt(dot(psi, psi)), psi); print("E", E, "s", round(time.time() - t0), flush=True)
s6 = np.array([m for m in range(1 << N) if bin(m).count("1") == 6], np.int64); st = np.asarray(st, np.int64)
def ann(i):
    m = np.flatnonzero((st >> i) & 1); sg = 1.0 - 2.0 * np.array([bin(int(s) & ((1 << i) - 1)).count("1") % 2 for s in st[m]]); return sp.csr_matrix((sg, (np.searchsorted(s6, st[m] ^ (1 << i)), m)), shape=(len(s6), len(st)))
A = [ann(i) for i in range(N)]; psi = np.asarray(psi)                                                    # psi[up, dn]
def phi(i, j): f = lambda a, b: (A[b] @ (A[a] @ psi).T).T; return (f(i, j) + f(j, i)) / 2 ** .5
def gmat(M): r = M @ M.T; q = [A[i] @ r for i in range(N)]; return np.array([[float((A[k].multiply(q[i])).sum()) for i in range(N)] for k in range(N)])
Gu, Gd = gmat(psi), gmat(psi.T); print("trace", np.trace(Gu), np.trace(Gd), flush=True)
def wick(p, q): (a, b), (c, d) = p, q; U, D = Gu, Gd; return (U[a, c] * D[b, d] + U[b, c] * D[a, d] + U[a, d] * D[b, c] + U[b, d] * D[a, c]) / 2
vert = xy[e[:, 0], 0] == xy[e[:, 1], 0]; mid = (xy[e[:, 0], 0] + xy[e[:, 1], 0]) / 2; ref = [b for b in range(len(e)) if vert[b] and set(xy[e[b], 1]) == {0, 1}]; F = {b: phi(*e[b]) for b in ref}; acc = {}
for bp in range(len(e)):
    f = phi(*e[bp])
    for b in ref:
        if set(e[b]) & set(e[bp]): continue
        d = abs(mid[b] - mid[bp]); v = float(np.vdot(f, F[b])); acc.setdefault(("vv" if vert[bp] else "vh", float(d)), []).append((v, v - wick(e[bp], e[b])))
out = {f"{k[0]}_{k[1]:g}": dict(P=float(np.mean([a for a, _ in v])), conn=float(np.mean([c for _, c in v])), n=len(v)) for k, v in sorted(acc.items())}
json.dump(dict(E=float(E), pairs=out), open("exact_pairs_4x4.json", "w")); print(json.dumps(out, indent=0)); print("EXACT PAIRS DONE", round(time.time() - t0), "s")
