"""Exact ground state of the 4x4 PBC Hubbard model at (8 up, 8 dn) by Lanczos, float64, CPU.

The sector has C(16,8)^2 = 165,636,900 states. Writing the state as a matrix X[up, dn]:
    H X = K X + X K^T + U * D o X,   D[up, dn] = number of doubly occupied sites,
so only the 12870 x 12870 sparse single-spin hopping matrix K is ever stored.
Modes are Jordan-Wigner ordered within each spin; inter-spin signs cancel as K conserves N_sigma.

Two passes: pass 1 finds E, pass 2 (--vec) rebuilds the ground vector for overlap diagnostics.
"""
import argparse, itertools, json, os, time
import numpy as np, scipy.sparse as sp
from scipy.linalg import eigh_tridiagonal
import numba as nb

L, N = 4, 16


def edges(Lx=4, Ly=4):
    e = set()
    for x in range(Lx):
        for y in range(Ly):
            i = x * Ly + y
            for j in (((x + 1) % Lx) * Ly + y, x * Ly + (y + 1) % Ly):
                if i != j: e.add((min(i, j), max(i, j)))
    return sorted(e)


def hop_matrix(n_sites, n_el, edge_list, t=1.0):
    states = np.array([sum(1 << i for i in c) for c in itertools.combinations(range(n_sites), n_el)], dtype=np.int64)
    states.sort(); idx = {int(s): k for k, s in enumerate(states)}
    r, c, v = [], [], []
    for k, s in enumerate(map(int, states)):
        for i, j in edge_list:
            if ((s >> i) & 1) != ((s >> j) & 1):
                between = ((1 << j) - 1) & ~((1 << (i + 1)) - 1)
                r.append(idx[s ^ (1 << i) ^ (1 << j)]); c.append(k)
                v.append(-t * (-1) ** bin(s & between).count("1"))
    return states, sp.csr_matrix((v, (r, c)), shape=(len(states),) * 2)


@nb.njit(parallel=True, fastmath=True)
def apply_h(indptr, indices, data, states, U, X, Y):
    n = X.shape[0]
    for a in nb.prange(n):
        y = Y[a]; xa = X[a]
        for b in range(n):                                   # U D o X  +  X K^T
            s = states[a] & states[b]; c = 0
            while s: s &= s - 1; c += 1
            acc = U * c * xa[b]
            for p in range(indptr[b], indptr[b + 1]): acc += data[p] * xa[indices[p]]
            y[b] = acc
        for p in range(indptr[a], indptr[a + 1]):             # K X
            w = data[p]; xr = X[indices[p]]
            for b in range(n): y[b] += w * xr[b]


@nb.njit(parallel=True)
def dot(X, Y):
    s = 0.0
    for a in nb.prange(X.shape[0]):
        t = 0.0
        for b in range(X.shape[1]): t += X[a, b] * Y[a, b]
        s += t
    return s


@nb.njit(parallel=True)
def axpy(c, X, Y):                       # Y += c X
    for a in nb.prange(X.shape[0]):
        for b in range(X.shape[1]): Y[a, b] += c * X[a, b]


@nb.njit(parallel=True)
def scale(c, X):
    for a in nb.prange(X.shape[0]):
        for b in range(X.shape[1]): X[a, b] *= c


def start_vector(n, seed=7):
    X = np.random.default_rng(seed).standard_normal((n, n)); scale(1 / np.sqrt(dot(X, X)), X); return X


def lanczos(K, states, U, tol=1e-10, kmax=250, coeffs=None):
    """coeffs=None: returns (E, alphas, betas, ritz). Otherwise replays and accumulates the ground vector."""
    n = K.shape[0]; ip, ix, dt = K.indptr.astype(np.int64), K.indices.astype(np.int64), K.data
    v = start_vector(n); vm = np.zeros_like(v); w = np.empty_like(v)
    A, B, E_old = [], [], np.inf
    psi = None if coeffs is None else coeffs[0] * v
    for k in range(kmax if coeffs is None else len(coeffs) - 1):
        apply_h(ip, ix, dt, states, U, v, w)
        a = dot(v, w); A.append(a); axpy(-a, v, w)
        if k: axpy(-B[-1], vm, w)
        b = np.sqrt(dot(w, w)); B.append(b); scale(1 / b, w)
        vm, v, w = v, w, vm
        if coeffs is not None: axpy(coeffs[k + 1], v, psi); continue
        if k >= 10 and k % 5 == 0:
            ev, U_ = eigh_tridiagonal(A, B[:-1], select="i", select_range=(0, 0))
            if abs(b * U_[-1, 0]) < tol ** 0.5 and abs(ev[0] - E_old) < tol: return ev[0], A, B, U_[:, 0]
            E_old = ev[0]
    if coeffs is None: raise RuntimeError("Lanczos did not converge")
    return psi


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--U", type=float, nargs="+", default=[2., 4., 8.])
    ap.add_argument("--vec", action="store_true"); ap.add_argument("--vecdir", default=os.path.expanduser("~/hubbard_ed"))
    args = ap.parse_args()
    states, K = hop_matrix(N, 8, edges()); assert abs(K - K.T).nnz == 0 and len(edges()) == 32
    out = json.load(open("exact_energies.json")) if os.path.exists("exact_energies.json") else {}
    for U in args.U:
        t0 = time.time(); E, A, B, c = lanczos(K, states, U); rec = dict(E=E, E_per_site=E / N, iters=len(A))
        if args.vec:
            psi = lanczos(K, states, U, coeffs=c); scale(1 / np.sqrt(dot(psi, psi)), psi)
            h = np.empty_like(psi); apply_h(K.indptr.astype(np.int64), K.indices.astype(np.int64), K.data, states, U, psi, h)
            e = dot(psi, h); axpy(-e, psi, h); rec["residual_norm"] = float(np.sqrt(dot(h, h))); rec["rayleigh"] = e
            rec["asym_updn"] = float(np.abs(np.abs(psi) - np.abs(psi.T)).max())
            os.makedirs(args.vecdir, exist_ok=True); np.save(f"{args.vecdir}/psi_U{U:g}.npy", psi.astype(np.float32)); del psi, h
        rec["seconds"] = time.time() - t0; out[f"{U:g}"] = rec; print(f"U={U:g}", rec, flush=True)
        json.dump(out, open("exact_energies.json", "w"), indent=1)


if __name__ == "__main__":
    main()
