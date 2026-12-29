"""Symmetry quantum numbers and double occupancy of the exact ground states (from exact_diag.py --vec)."""
import json, os, itertools
import numpy as np
from exact_diag import hop_matrix, edges
from model import XY, L
states, _ = hop_matrix(16, 8, edges()); bits = ((states[:, None] >> np.arange(16)) & 1).astype(bool)
occ = np.array([np.flatnonzero(b) for b in bits])
iu = np.triu_indices(8, 1)
def signed_perm(pm):
    q = pm[occ]; sg = 1 - 2 * ((q[:, iu[0]] > q[:, iu[1]]).sum(1) % 2)
    return np.searchsorted(states, (1 << q).sum(1)), sg.astype(np.float32)
x, y = XY.T; site = lambda a, b: (a % L) * L + (b % L)
ops = {"Tx": site(x + 1, y), "Ty": site(x, y + 1), "C4": site(-y, x), "mirror_x": site(-x, y), "mirror_diag": site(y, x)}
Ex = json.load(open("exact_energies.json"))
for U in ("2", "4", "8"):
    psi = np.load(os.path.expanduser(f"~/hubbard_ed/psi_U{U}.npy")); r = {}
    for k, pm in ops.items():
        idx, sg = signed_perm(pm)                      # (g psi)[idx_a, idx_b] = sg_a sg_b psi[a, b]
        r[k] = round(float(np.einsum("ab,ab,a,b->", psi[np.ix_(idx, idx)], psi, sg, sg, optimize=False, dtype=np.float64)), 4)
    r["spin_flip"] = round(float(np.einsum("ab,ba->", psi, psi, dtype=np.float64)), 4)
    p2 = psi.astype(np.float64) ** 2
    D = sum((bits[:, i] @ p2 @ bits[:, i]) for i in range(16)) / 16
    print("U", U, "E", round(Ex[U]["E"], 6), "residual", f'{Ex[U]["residual_norm"]:.1e}', r, "docc/site", round(D, 5), flush=True); del psi, p2
