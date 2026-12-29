"""U=0 shell structure of the 6x6 PBC Hubbard model and the U->0 ground state inside the open shell.

    ./w.sh python shell_analysis_6x6.py          (CPU only, writes shell_6x6.json)

1. single-particle spectrum, filling, degeneracy for (18,18) and (16,16)
2. degenerate perturbation theory: diagonalise U sum_i n_up n_dn exactly within the shell
   (C(10,5)^2 = 63504 and C(10,3)^2 = 14400 states) -> spin, momentum, C4v character of the true U->0 state
3. half filling: spin content of the antiferromagnetic determinant and the angles that project it on S=0
"""
import os; os.environ.setdefault("OMP_NUM_THREADS", "8")
import itertools, json
from math import comb
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
from numpy.polynomial.legendre import leggauss, legval

L, N = 6, 36
XY = np.array([(x, y) for x in range(L) for y in range(L)])
site = lambda a, b: (a % L) * L + b % L
H = np.zeros((N, N))
for i, (x, y) in enumerate(XY):
    for dx, dy in ((1, 0), (0, 1)):
        j = site(x + dx, y + dy); H[i, j] = H[j, i] = -1
w, v = np.linalg.eigh(H)
C, S = v[:, w < -1e-8], v[:, abs(w) < 1e-8]          # closed shell, E=0 shell
NC, NS = C.shape[1], S.shape[1]


class Shell:
    """m up + m dn electrons in the NS degenerate orbitals; states are matrices X[dets_up, dets_dn]."""
    def __init__(s, m):
        s.m, s.dets = m, np.array(list(itertools.combinations(range(NS), m))); s.D = len(s.dets)
        ix = {tuple(d): k for k, d in enumerate(s.dets)}
        s.G = np.zeros((NS, NS, s.D, s.D))            # G[p,q] = c+_p c_q
        for k, d in enumerate(s.dets):
            for a, q in enumerate(d):
                for p in range(NS):
                    if p != q and p in d: continue
                    l = list(d); l[a] = p; o = np.argsort(l)
                    sg = (-1) ** sum(l[i] > l[j] for i, j in itertools.combinations(range(m), 2))
                    s.G[p, q, ix[tuple(np.array(l)[o])], k] = sg
        nc = (C ** 2).sum(1)
        s.n = np.einsum("ip,iq,pqab->iab", S, S, s.G, optimize=True) + nc[:, None, None] * np.eye(s.D)
    def V(s, X): return (s.n @ X @ s.n).sum(0)
    def S2(s, X): return s.m * X - np.einsum("qpab,bc,pqdc->ad", s.G, X, s.G, optimize=True)
    def minors(s, O): return np.linalg.det(O[s.dets])   # (NS,m) shell orbitals -> D-vector
    def rep(s, pm):
        P = np.zeros((N, N)); P[pm, np.arange(N)] = 1; R = S.T @ P @ S
        return np.linalg.det(R[s.dets[:, None, :, None], s.dets[None, :, None, :]])   # closed-shell factor is det^2 = 1
    def ground_manifold(s, E1=None):
        """All states of the lowest first-order level. Lanczos misses exact copies, so this is a dense
        diagonalisation in the flip-even (S even) and flip-odd (S odd) subspaces when it fits."""
        iu = [np.triu_indices(s.D, 0), np.triu_indices(s.D, 1)]; res = []
        for sg, (i, j) in zip((1, -1), iu):
            nr = np.where(i == j, 1.0, 2 ** .5)
            M = np.zeros((len(i), len(i)))
            for n in s.n: M += n[np.ix_(i, i)] * n[np.ix_(j, j)] + sg * n[np.ix_(i, j)] * n[np.ix_(j, i)]
            M *= np.outer(nr, nr) / 2
            e, u = np.linalg.eigh(M); res.append((sg, i, j, nr, e, u))
        e0 = min(r[4][0] for r in res); X = []
        for sg, i, j, nr, e, u in res:
            for c in u[:, e < e0 + 1e-7].T:
                Z = np.zeros((s.D, s.D)); Z[i, j] = c * nr / 2; Z += sg * Z.T; Z /= np.sqrt((Z ** 2).sum()); X.append(Z)
        return e0, np.array(X), [r[4] for r in res]


def resolve(sh, X, T, pg):
    """Split a degenerate manifold by S^2, momentum star and C4v irreps."""
    f = lambda Z, Y: np.einsum("aij,bij->ab", Y, Z); rows = []
    e, u = np.linalg.eigh(f(np.array([sh.S2(z) for z in X]), X)); Sv = ((np.sqrt(1 + 4 * e.clip(0)) - 1) / 2).round(3)
    for s0 in np.unique(Sv):
        Y = np.einsum("ai,abc->ibc", u[:, Sv == s0], X); n = len(Y)
        Tx, Ty = (f(np.array([t @ z @ t.T for z in Y]), Y) for t in T)
        P = {c: [f(np.array([p @ z @ p.T for z in Y]), Y) for p in ps] for c, ps in pg.items()}
        mom = {}
        for kx in range(L):
            for ky in range(L):
                pr = sum(np.exp(-2j * np.pi * (kx * a + ky * b) / L) * np.linalg.matrix_power(Tx, a) @ np.linalg.matrix_power(Ty, b) for a in range(L) for b in range(L)) / N
                d = int(round(np.trace(pr).real))
                if d == 0: continue
                lab = d
                if (kx, ky) in ((0, 0), (3, 3)):
                    ch = {c: np.mean([np.trace(pr @ p).real for p in ps]) for c, ps in P.items()}
                    irr = {**{v: k for k, v in IRREP.items()}, "E": (0, -2, 0, 0)}
                    lab = {g: int(round((d * (2 if g == "E" else 1) + 2 * q[0] * ch["C4"] + q[1] * ch["C2"] + 2 * q[2] * ch["sv"] + 2 * q[3] * ch["sd"]) / 8)) for g, q in irr.items()}
                    lab = {g: m for g, m in lab.items() if m}
                mom[f"({kx},{ky})"] = lab
        rows.append(dict(S=float(s0), n=n, momenta=mom))
    return rows


# site permutations of C4v about a site, by class
x, y = XY.T
PG = {"C4": [site(-y, x), site(y, -x)], "C2": [site(-x, -y)], "sv": [site(x, -y), site(-x, y)], "sd": [site(y, x), site(-y, -x)]}
IRREP = {(1, 1, 1, 1): "A1", (1, 1, -1, -1): "A2", (-1, 1, 1, -1): "B1", (-1, 1, -1, 1): "B2"}


def main():
    out = {}
    lev, cnt = np.unique(w.round(9), return_counts=True)
    print("6x6 PBC single-particle levels (per spin):"); acc = 0
    for a, b in zip(lev, cnt):
        acc += b
        if a < 1.1: print(f"   E = {a:+.1f} t   x{b:2d}   cumulative {acc}")
    out["levels"] = [[float(a), int(b)] for a, b in zip(lev, cnt)]
    print("closed-shell fillings per spin:", np.cumsum(cnt).tolist())
    for name, ne in (("hf", 18), ("doped", 16)):
        m = ne - NC; E0 = 2 * np.sort(w)[:ne].sum(); deg = comb(NS, m) ** 2; U1 = ne * ne / N
        print(f"\n=== ({ne},{ne})  n={2*ne/N:.4f}  Hilbert space {comb(N, ne)**2:.2e}  U=0 energy {E0:+.4f} t = {E0/N:+.6f} t/site")
        print(f"    {m} up + {m} dn electrons in {NS} orbitals at E=0 -> {'OPEN' if deg > 1 else 'closed'} shell, {deg} degenerate U=0 states")
        sh = Shell(m); T = [sh.rep(site(XY[:, 0] + a, XY[:, 1] + b)) for a, b in ((1, 0), (0, 1))]
        pg = {c: [sh.rep(p) for p in ps] for c, ps in PG.items()}
        if name == "hf":      # Lieb: spins 0..5 once each. The AFM determinant contains exactly one state of each spin.
            q, u = np.linalg.eigh(S.T @ np.diag((-1.0) ** XY.sum(1)) @ S)
            Xa = np.outer(sh.minors(u[:, 5:]), sh.minors(u[:, :5])); X = []
            for s0 in range(m + 1):
                Z = Xa.copy()
                for s1 in range(m + 1):
                    if s1 != s0: Z = (sh.S2(Z) - s1 * (s1 + 1) * Z) / (s0 * (s0 + 1) - s1 * (s1 + 1))
                X.append(Z / np.sqrt((Z ** 2).sum()))
            X = np.array(X); e0 = (X[0] * sh.V(X[0])).sum(); res = max(np.abs(sh.V(z) - e0 * z).max() for z in X)
            op = LinearOperator((sh.D ** 2,) * 2, matvec=lambda x: sh.V(x.reshape(sh.D, sh.D)).ravel(), dtype=float)
            print(f"    the 6 spin components of the AFM determinant are eigenstates (residual {res:.1e}); Lanczos lower bound check: {eigsh(op, k=1, which='SA', tol=1e-12)[0][0]:.8f}")
        else: e0, X, ev = sh.ground_manifold(); print("    next first-order levels:", np.unique(np.concatenate(ev).round(6))[:5])
        rows = resolve(sh, X, T, pg)
        print(f"    first-order ground energy E1/U = {e0:.6f} (uncorrelated {U1:.4f}), {len(X)}-fold degenerate:")
        for r in rows: print(f"      S={r['S']:.0f}: {r['n']} state(s), momentum (units 2pi/6): content", r["momenta"])
        out[name] = dict(ne=ne, shell_electrons=m, E0=float(E0), n_degenerate=deg, E1_uncorrelated=U1, E1=float(e0), n_ground=len(X), content=rows)
        if name == "hf":
            q, u = np.linalg.eigh(S.T @ np.diag((-1.0) ** XY.sum(1)) @ S)
            print("    staggered density in the shell has eigenvalues", q.round(6), "-> splits exactly onto the sublattices")
            B, A = sh.minors(u[:, :5]), sh.minors(u[:, 5:]); Xa = np.outer(A, B); nrm = (Xa ** 2).sum()
            # spin content by projecting with the S^2 Casimir
            wS = []
            for s0 in range(m + 1):
                Z = Xa.copy()
                for s1 in range(m + 1):
                    if s1 != s0: Z = (sh.S2(Z) - s1 * (s1 + 1) * Z) / (s0 * (s0 + 1) - s1 * (s1 + 1))
                wS.append(Z)
            c2 = np.array([(z ** 2).sum() for z in wS]) / nrm
            print("    AFM determinant (up on A, dn on B): E1/U = %.5f, weight on S=0..%d:" % ((Xa * sh.V(Xa)).sum() / nrm, m), c2.round(4))
            zero = wS[0] / np.sqrt((wS[0] ** 2).sum()); g = X[0]  # S=0 member
            print(f"    its S=0 part: E1/U = {(zero * sh.V(zero)).sum():.6f}")
            P = lambda s_, c: legval(c, np.eye(m + 1)[s_])
            for lab, cs, ws in (("4x4 recipe: one angle, cos b = 1/sqrt3", [3 ** -.5], [1.]),
                                ("two angles (Gauss-Legendre n=3): cos b = 0, sqrt(3/5); weights 4/9, 5/9", [0.0, 0.6 ** .5], [4 / 9, 5 / 9])):
                amp = [sum(wi * P(s_, ci) for ci, wi in zip(cs, ws)) for s_ in range(m + 1)]
                evn = np.array([c2[s_] * amp[s_] ** 2 * (s_ % 2 == 0) for s_ in range(m + 1)])
                print(f"    {lab}\n        after flip projection, weight on S=0,2,4: {(evn / evn.sum())[::2].round(6)}")
            out[name]["afm_spin_weights"] = c2.tolist()
        np.savez_compressed(f"shell_6x6_{name}.npz", X=X, S=S, C=C)
    json.dump(out, open("shell_6x6.json", "w"), indent=1)


if __name__ == "__main__": main()
