"""U -> 0 limit: degenerate perturbation theory for 3 up + 3 dn electrons in the 6 E=0 orbitals.
How much of the true shell ground state does a candidate reference determinant capture?"""
import itertools, numpy as np
from model import XY, L, N, symmetry_group
H = np.zeros((N, N))
for i, (x, y) in enumerate(XY):
    for dx, dy in ((1, 0), (0, 1)):
        j = ((x + dx) % L) * L + (y + dy) % L; H[i, j] = H[j, i] = -1
w, v = np.linalg.eigh(H); C, S = v[:, w < -1e-8], v[:, abs(w) < 1e-8]
dets = list(itertools.combinations(range(6), 3)); ix = {d: k for k, d in enumerate(dets)}
nc = (C @ C.T).diagonal()
# one-body density operators n_i restricted to the shell, in the 20-dim one-spin space
def one_body(A):
    M = np.zeros((20, 20))
    for d in dets:
        for q in d:
            for p in range(6):
                if p != q and p in d: continue
                l = list(d); l[l.index(q)] = p; s = sorted(l); sg = (-1) ** sum(l[a] > l[b] for a, b in itertools.combinations(range(3), 2))
                M[ix[tuple(s)], ix[d]] += sg * A[p, q]
    return M
ns = [one_body(np.outer(S[i], S[i])) + nc[i] * np.eye(20) for i in range(N)]
V = sum(np.kron(n, n) for n in ns); e, u = np.linalg.eigh(V); gs = u[:, 0]
print("shell energies E1/U:", np.round(e[:12], 5), "| degeneracy", int((abs(e - e[0]) < 1e-9).sum()))
minors = lambda O: np.array([np.linalg.det(O[list(d)]) for d in dets])         # shell orbitals (6,3) -> 20-vector
def afm(sign):
    m, r = np.linalg.eigh(S.T @ np.diag(sign * (-1.0) ** XY.sum(1)) @ S); return r[:, :3]
vec = np.kron(minors(afm(1)), minors(afm(-1)))
print(f"AFM determinant: <V>/U={vec @ V @ vec:.5f}  overlap^2 with GS = {(vec @ gs) ** 2:.4f}")
def rep(pm):                                                                 # action of a site permutation in the shell
    P = np.zeros((N, N)); P[pm, np.arange(N)] = 1; R = S.T @ P @ S
    M = np.array([[np.linalg.det(R[np.ix_(a, b)]) for b in dets] for a in dets]); c = np.linalg.det(C.T @ P @ C); return np.kron(M, M) * c * c
flip = np.zeros((400, 400))
for a in range(20):
    for b in range(20): flip[a * 20 + b, b * 20 + a] = 1
x, y = XY.T; site = lambda a, b: (a % L) * L + b % L
T = [rep(p) for p in symmetry_group("trans")[0]]; pg = [rep(site(sx * (y if sw else x), sy * (x if sw else y))) for sx in (1, -1) for sy in (1, -1) for sw in (0, 1)]
PT, PF, PG = sum(T) / 16, (np.eye(400) + flip) / 2, sum(pg) / 8
for name, Pm in (("flip", PF), ("trans+flip", PF @ PT), ("trans+flip+C4v", PF @ PT @ PG)):
    q = Pm @ vec; n = np.linalg.norm(q); q = q / n if n > 1e-9 else q; print(f"  projected on {name:15s} norm^2={n*n:.4f} <V>/U={q @ V @ q:.5f} overlap^2={(q @ gs) ** 2:.4f}")
print("GS characters: flip %.2f trans %.2f C4v %.2f" % (gs @ PF @ gs, gs @ PT @ gs, gs @ PG @ gs), "| singular values of GS matrix (product-det rank):", np.round(np.linalg.svd(gs.reshape(20, 20))[1][:10], 3))
# best single product determinant for the bare shell GS, and with projections (random-restart optimisation)
from scipy.optimize import minimize
def cost(z, Pm):
    A, B = z[:18].reshape(6, 3), z[18:].reshape(6, 3); q = Pm @ np.kron(minors(A), minors(B)); return q @ V @ q / (q @ q)
for name, Pm in (("none", np.eye(400)), ("flip", PF), ("trans+flip", PF @ PT), ("trans+flip+C4v", PF @ PT @ PG)):
    r = min((minimize(cost, np.random.default_rng(k).normal(size=36), args=(Pm,), method="BFGS") for k in range(12)), key=lambda r: r.fun)
    print(f"  best single det, projection {name:15s}: <V>/U={r.fun:.5f} (GS {e[0]:.5f})")
