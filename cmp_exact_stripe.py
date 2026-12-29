"""Compare the 4x4 validation runs with the exact solution: E, D, n(x), full spin and charge correlation matrices, pairing sanity."""
import json, os, numpy as np
ex = json.load(open("exact_4x4_doped.json"))
for ky in (0, 2):
    fn = f"runs/stripe_val4x4_ky{ky}/eval.json"
    if not os.path.exists(fn): continue
    for U, r in json.load(open(fn))["final"].items():
        x = ex[f"cyl_U{U}"]; same = round(x["Ty"]) == (1 if ky == 0 else -1); z = lambda a, e, b: (np.array(a) - np.array(b)) / np.maximum(np.array(e), 1e-9)
        nx = np.array(x["n"]); s = z(r["SzSz"], r["SzSz_err"], x["SzSz"]); c = np.array(r["NN_conn"]) - (np.array(x["NN"]) - np.outer(nx, nx))
        print(f"ky={ky} U={U}: rel E {(r['E']-x['E'])/abs(x['E']):+.2e} ({(r['E']-x['E'])/r['err']:+.1f} sigma) var/N {r['var']/16:.4f} D {r['docc']:.5f} vs {x['D']:.5f} S2 {r['S2']:.4f}({r['S2_err']:.4f}) sector {'MATCHES' if same else 'is NOT'} the exact ground state")
        print(f"     hole(x) {np.round(r['hole_x'],4)} exact {np.round(1-nx.reshape(4,4).mean(1),4)} | max |dSzSz| {np.abs(np.array(r['SzSz'])-np.array(x['SzSz'])).max():.4f} (largest exact {np.abs(np.array(x['SzSz'])).max():.3f}) rms z {np.sqrt((s**2).mean()):.2f} | max |dNN| {np.abs(c).max():.4f}")
