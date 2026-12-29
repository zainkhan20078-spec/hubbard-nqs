"""U -> 0 ground state of the Hubbard model on 4-leg lattices at 1/8 doping (torus and open-x cylinder).

    ./w.sh python shell_analysis_8x4.py            (CPU only, writes shell_8x4.json and shell_8x4.npz)

1. single-particle levels and filling for N_up = N_dn = 7/16 N
2. degenerate perturbation theory inside the open shell: first order in U, then exact second order
   (all intermediate states) inside the lowest first-order level
3. spin, momentum and x-reflection of the result, and the lowest S = 0 state written as closed-shell
   determinants: a two-electron singlet  sum_pq A_pq c+_p,up c+_q,dn  has a symmetric A, so its eigenvectors d_k
   give  sum_k lam_k |d_k,up d_k,dn>,  where every single determinant is already an exact singlet
4. which stripe wavevectors fit on each lattice
"""
import os; os.environ.setdefault("OMP_NUM_THREADS", "8")
import json, sys
import numpy as np


def lattice(Lx, Ly, open_x):
    XY = np.array([(x, y) for x in range(Lx) for y in range(Ly)]); N = Lx * Ly; H = np.zeros((N, N))
    for i, (x, y) in enumerate(XY):
        for dx, dy in ((1, 0), (0, 1)):
            if open_x and x + dx == Lx: continue
            j = (x + dx) % Lx * Ly + (y + dy) % Ly; H[i, j] -= 1; H[j, i] -= 1
    return XY, H


def perm(XY, Lx, Ly, f):
    a, b = f(*XY.T); return (a % Lx) * Ly + b % Ly


def nice(P, S):
    """P: site permutation -> matrix in the shell orbitals S."""
    R = np.zeros((len(P), len(P))); R[P, np.arange(len(P))] = 1; return S.T @ R @ S


def one_spin(occ_closed, shell, N, phi):
    """Single excitations of the determinants |closed + shell orbital a>. Returns energies' index sets and n_i[A, a, i]."""
    dets, rows = {}, []
    for a in shell:
        d = tuple(sorted(occ_closed + [a]))
        rows.append((d, sum(phi[:, q] ** 2 for q in d), d))
        for q in d:
            for p in range(N):
                if p in d: continue
                l = list(d); l[l.index(q)] = p; o = np.argsort(l); sg = (-1) ** sum(l[i] > l[j] for i in range(len(l)) for j in range(i + 1, len(l)))
                rows.append((tuple(np.array(l)[o]), sg * phi[:, p] * phi[:, q], d))
    refs = [tuple(sorted(occ_closed + [a])) for a in shell]
    for r in refs: dets.setdefault(r, len(dets))
    for A, _, _ in rows: dets.setdefault(A, len(dets))
    n = np.zeros((len(dets), len(shell), phi.shape[0]))
    for A, v, d in rows: n[dets[A], refs.index(d)] += v
    return list(dets), n


def analyse(Lx, Ly, open_x, ne):
    XY, H = lattice(Lx, Ly, open_x); N = Lx * Ly; w, v = np.linalg.eigh(H); ef = w[ne - 1]
    closed = [i for i in range(N) if w[i] < ef - 1e-8]; shell = [i for i in range(N) if abs(w[i] - ef) < 1e-8]; m, NS = ne - len(closed), len(shell)
    lev, cnt = np.unique(w.round(9), return_counts=True)
    print(f"\n=== {Lx}x{Ly} {'cylinder (open x)' if open_x else 'torus'}  ({ne},{ne})  n = {2*ne/N}")
    acc = 0
    for a, b in zip(lev, cnt):
        acc += b
        if a < ef + 0.7: print(f"   e = {a:+.4f} t  x{b}   cumulative {acc}" + ("   <- Fermi level" if abs(a - ef) < 1e-6 else ""))
    E0 = 2 * w[:ne].sum(); print(f"   U=0 energy {E0:+.6f} t = {E0/N:+.6f} per site;  shell: {m} up + {m} dn in {NS} orbitals" + (" -> CLOSED" if m == NS else ""))
    out = dict(Lx=Lx, Ly=Ly, open_x=open_x, ne=ne, E0=float(E0), fermi=float(ef), shell_orbitals=NS, shell_electrons=m, levels=[[float(a), int(b)] for a, b in zip(lev, cnt)])
    if m == NS: out["closed"] = True; return out, None
    if m != 1: print("   shell with more than one electron per spin: only the level scheme is reported"); return out, None
    S = v[:, shell]
    if open_x or True:                                     # fix a real symmetry-adapted basis: diagonalise a generic y-dependent, x-smooth probe
        probe = np.diag(np.cos(np.pi * XY[:, 1]) + 0.1234 * np.cos(2 * np.pi * XY[:, 0] / Lx * 2) + 0.05 * np.cos(2 * np.pi * XY[:, 0] / Lx)); S = S @ np.linalg.eigh(S.T @ probe @ S)[1]; v = v.copy(); v[:, shell] = S
    dets, n = one_spin(closed, shell, N, v); e1 = np.array([w[list(d)].sum() for d in dets]); D = NS
    nS = n[:D].transpose(2, 0, 1)                          # n_i inside the shell
    H1 = np.einsum("iac,ibd->abcd", nS, nS).reshape(D * D, D * D)
    e, u = np.linalg.eigh(H1); low = e < e[0] + 1e-9; P = u[:, low]
    first = np.unique(e.round(7), return_counts=True)
    print("   first order  E1/U:", ", ".join(f"{a:.6f} (x{b})" for a, b in zip(*first)))
    Eab = e1[:, None] + e1[None]; mask = np.ones_like(Eab, bool); mask[:D, :D] = False
    V = np.einsum("Aai,Bbi->ABab", n, n, optimize=True).reshape(len(dets), len(dets), D * D) @ P
    gap = Eab - E0; assert gap[mask].min() > 1e-6, "accidental degeneracy outside the shell"
    H2 = -np.einsum("ABm,AB,ABn->mn", V, np.where(mask, 1 / np.where(mask, gap, 1), 0), V, optimize=True)
    # quantum numbers inside the lowest first-order level: X[a,b] = shell orbital of the up / dn electron
    X = P.T.reshape(-1, D, D); sw = np.einsum("mab,nba->mn", X, X)          # +1: symmetric in space = singlet, -1: triplet
    e2, c = np.linalg.eigh(H2); assert np.abs(sw @ H2 - H2 @ sw).max() < 1e-9
    Ty = nice(perm(XY, Lx, Ly, lambda x, y: (x, y + 1)), S); Rx = nice(perm(XY, Lx, Ly, lambda x, y: (Lx - 1 - x, y)), S); Tx = None if open_x else nice(perm(XY, Lx, Ly, lambda x, y: (x + 1, y)), S)
    lev2 = []; print("   second order inside that level (E2/U^2):")
    for a in np.unique(e2.round(7)):
        sel = np.abs(e2 - a) < 1e-6; Y = np.einsum("mk,mab->kab", c[:, sel], X); q = len(Y); ex = lambda O: np.einsum("kab,ac,bd,lcd->kl", Y, O, O, Y)
        s = np.einsum("kab,lba->kl", Y, Y); nsing = int(round((q + np.trace(s)) / 2))
        lab = {}
        for ky in range(Ly):
            pr = sum(np.exp(-2j * np.pi * ky * t / Ly) * np.linalg.matrix_power(ex(Ty), t) for t in range(Ly)) / Ly
            if Tx is None:
                if round(np.trace(pr).real): lab[f"ky={ky}"] = int(round(np.trace(pr).real))
            else:
                for kx in range(Lx):
                    p2 = sum(np.exp(-2j * np.pi * kx * t / Lx) * np.linalg.matrix_power(ex(Tx), t) for t in range(Lx)) / Lx; tr = np.trace(pr @ p2).real
                    if round(tr): lab[f"({kx},{ky})"] = int(round(tr))
        rx = np.linalg.eigvalsh((ex(Rx) + ex(Rx).T) / 2).round(3).tolist()
        lev2.append(dict(E2=float(a), n_singlet=nsing, n_triplet=q - nsing, momenta=lab, x_reflection=rx)); print(f"      {a:+.7f}: {nsing} singlet(s), {q-nsing} triplet(s) with Sz=0; momenta {lab}; x-reflection {rx}")
    # lowest singlet(s) at second order, as closed-shell determinants
    es, cs = np.linalg.eigh(sw); Q = cs[:, es > .5]; o = dict(first_order=[[float(a), int(b)] for a, b in zip(*first)], second_order=lev2); save = None
    if Q.shape[1]:
        f, g = np.linalg.eigh(Q.T @ H2 @ Q); k = int((f < f[0] + 1e-7).sum()); A = np.einsum("m,mab->ab", Q @ g[:, 0], X); lam, dk = np.linalg.eigh((A + A.T) / 2); keep = np.abs(lam) > 1e-6
        print(f"   lowest singlet: E2/U^2 = {f[0]:+.7f} ({k}-fold); singlet - triplet at this order: {f[0] - min(l['E2'] for l in lev2 if l['n_triplet']):+.7f} U^2" if any(l["n_triplet"] for l in lev2) else f"   lowest singlet E2/U^2 = {f[0]:+.7f}")
        print(f"   as closed-shell determinants: {keep.sum()} with weights {lam[keep].round(4).tolist()}"); print("   first-order energy of that singlet above the lowest level: 0 (it lies inside it)")
        orb = S @ dk[:, keep]; o.update(singlet_fold=k, det_weights=lam[keep].tolist()); save = dict(closed=v[:, closed], shell=orb, weights=lam[keep])
        # direct check of <S^2> = 0 for the assembled state with the minors formula: S^2 = N_dn-only + exchange = 0 for symmetric A
        print(f"   check: antisymmetric (triplet) weight of A = {np.abs(A - A.T).max():.1e}, norm {np.sum(A**2):.6f}")
    out.update(o); return out, save


def stripes(Lx, Ly, holes, open_x):
    print(f"\n   {Lx}x{Ly} {'cylinder' if open_x else 'torus'}, {holes} holes:")
    for name, per_len in (("filled (1 hole per site of stripe length)", 1.0), ("half-filled (1/2 hole per site)", .5)):
        ns = holes / (per_len * Ly); lam = Lx / ns; ok = float(ns).is_integer() and (open_x or ns % 2 == 0)
        print(f"      {name}: {ns:g} stripe(s), charge period {lam:g}, spin period {2*lam:g} -> " + ("fits" if ok else f"does NOT close: {ns:g} antiphase wall(s) on a ring of {Lx} is odd") +
              f"; q_charge = {2/lam:g} pi, q_spin = pi -+ {1/lam:g} pi")


if __name__ == "__main__":
    out, arr = {}, {}
    for Lx, open_x in ((8, False), (8, True), (16, True)):
        r, s = analyse(Lx, 4, open_x, 7 * Lx * 4 // 16); key = f"{Lx}x4_{'cyl' if open_x else 'pbc'}"; out[key] = r
        if s: arr.update({f"{key}_{k}": a for k, a in s.items()})
    print("\n=== stripe commensurability at 1/8 doping (each stripe is one antiphase wall of the spins)")
    stripes(8, 4, 4, False); stripes(8, 4, 4, True); stripes(16, 4, 8, True)
    json.dump(out, open("shell_8x4.json", "w"), indent=1); np.savez("shell_8x4.npz", **arr)
