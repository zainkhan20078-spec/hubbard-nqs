"""Exact 4x4 references at the same 1/8 doping as the production runs: (7,7), torus and open-x cylinder. CPU, float64.
Writes exact_4x4_doped.json: energy, D, density and spin correlations, y-momentum sector, S^2 and d-wave pair correlations."""
import json, time, sys
import numpy as np
from exact_diag import hop_matrix, lanczos, scale, dot, apply_h, axpy
from model_stripe import geometry
out = {}
for open_x in (True, False):
    g = geometry(4, 4, open_x); st, K = hop_matrix(16, 7, [tuple(map(int, e)) for e in g["edges"]]); occ = ((st[:, None] >> np.arange(16)) & 1).astype(float)
    for U in (2.0, 4.0, 8.0):
        t0 = time.time(); E, A, B, c = lanczos(K, st, U, kmax=400); psi = lanczos(K, st, U, coeffs=c); scale(1 / np.sqrt(dot(psi, psi)), psi)
        h = np.empty_like(psi); apply_h(K.indptr.astype(np.int64), K.indices.astype(np.int64), K.data, st, U, psi, h); axpy(-E, psi, h); res = float(np.sqrt(dot(h, h))); del h
        w = psi ** 2; nu, nd = occ.T @ w.sum(1), occ.T @ w.sum(0); ud = occ.T @ w @ occ; uu, dd = (occ.T * w.sum(1)) @ occ, (occ.T * w.sum(0)) @ occ
        # y shift: permute sites in both spin blocks, with the reordering sign of each block
        def act(pm):
            t = np.zeros(len(st), np.int64)
            for i in range(16): t |= ((st >> i) & 1) << pm[i]
            sg = np.ones(len(st))
            for k in range(len(st)):
                q = pm[np.flatnonzero(occ[k])]; sg[k] = (-1) ** sum(int((q[i] > q[i + 1:]).sum()) for i in range(7))
            ix = np.searchsorted(st, t); return ix, sg
        ch = {}
        for nm, pm in (("Ty", g["ty"][1]), ("Rx", g["rx"])): ix, sg = act(pm); ch[nm] = float((psi * (psi[np.ix_(ix, ix)] * np.outer(sg, sg))).sum())
        r = dict(E=E, e=E / 16, residual=res, D=float(np.trace(ud) / 16), n=(nu + nd).tolist(), SzSz=((uu + dd - ud - ud.T) / 4).tolist(), NN=(uu + dd + ud + ud.T).tolist(), swap=float((psi * psi.T).sum()), **ch, sec=time.time() - t0)
        out[f"{'cyl' if open_x else 'pbc'}_U{U:g}"] = r; json.dump(out, open("exact_4x4_doped.json", "w")); print("cyl" if open_x else "pbc", U, {k: v for k, v in r.items() if k not in ("SzSz", "NN", "n")}, "n(x):", (nu + nd).reshape(4, 4).mean(1).round(4), flush=True)
