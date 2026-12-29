"""Final table, variance extrapolation, exact-overlap check and summary figure.

    ./w.sh python analyze.py --run runs/main            (--no-fidelity skips the ED-vector check)
Writes hubbard_4x4_convergence.png and summary.json.
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")
import argparse, json
import numpy as np

STAGES = (("A", 2.0), ("B", 4.0), ("C", 8.0))
COL = {2.0: "#257de0", 4.0: "#f47230", 8.0: "#00b894"}       # validated all-pairs (3 slots)
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def blocks(rows, size):
    n = len(rows) // size
    f = lambda k: np.array([r[k] for r in rows[:n * size]]).reshape(n, size)
    return f("step"), f("E"), f("var")


def extrapolate(rows, frac=0.5, size=10, n_boot=2000, seed=0):
    """Linear fit E = E0 + a * var over block averages of the last `frac` of the MinSR steps.
    Blocks use the median variance (single-batch variances are heavy-tailed near nodes)."""
    rows = rows[int(len(rows) * (1 - frac)):]; _, E, V = blocks(rows, size); e, v = E.mean(1), np.median(V, 1)
    fit = lambda i: np.polyfit(v[i], e[i], 1)
    a, e0 = fit(np.arange(len(e))); rng = np.random.default_rng(seed)
    b = np.array([fit(rng.integers(0, len(e), len(e))) for _ in range(n_boot)])
    lo, hi = np.percentile(b[:, 1], [16, 84]); r = np.corrcoef(v, e)[0, 1]
    return dict(E0=float(e0), err=float((hi - lo) / 2), slope=float(a), r=float(r), v=v.tolist(), e=e.tolist(),
                reliable=bool(r > 0.7 and v.max() / v.min() > 1.3))


def fidelity(run, stage, U, n=65536):
    """|<exact|psi>|^2 by sampling |psi|^2: F = <r>^2 / <r^2>, r = psi_exact / psi."""
    import jax, jax.numpy as jnp
    from train_curriculum import Trainer, parser
    from exact_diag import hop_matrix, edges
    path = os.path.expanduser(f"~/hubbard_ed/psi_U{U:g}.npy")
    if not os.path.exists(path): return None
    a = parser().parse_args(["--out", run]); cfg = json.load(open(f"{run}/config.json")); [setattr(a, k, v) for k, v in cfg.items() if k != "out"]
    T = Trainer(a); T.load(f"stage{stage}_sr"); T.build(U); T.vs.n_samples = n; x = np.asarray(T.vs.samples).astype(int)
    states, _ = hop_matrix(16, 8, edges()); psi = np.load(path, mmap_mode="r"); pw = 1 << np.arange(16); f = x.reshape(-1, 32)
    ex = psi[np.searchsorted(states, f[:, :16] @ pw), np.searchsorted(states, f[:, 16:] @ pw)].astype(np.float64)
    lp = np.asarray(T.vs.log_value(jnp.asarray(f))); r = (ex * np.exp(-(lp.real - lp.real.max())) * np.cos(lp.imag)).reshape(x.shape[:2])
    F = lambda q: q.mean() ** 2 / (q ** 2).mean(); rng = np.random.default_rng(0)
    bs = [F(r[rng.integers(0, len(r), len(r))]) for _ in range(200)]
    docc = (f[:, :16] * f[:, 16:]).sum(1).mean() / 16
    return dict(F=float(F(r)), err=float(np.std(bs)), docc=float(docc))


def figure(log, res, ext, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.2), dpi=160); (a1, a2), (a3, a4) = ax
    off, ticks = 0, []
    for st, U in STAGES:
        rows = [r for r in log if r["stage"] == st]
        if not rows: continue
        size = 10; m = len(rows) // size; g = lambda k: np.array([r[k] for r in rows[:m * size]]).reshape(m, size)
        s = off + np.arange(m) * size + size / 2; c = COL[U]; r = res[st]
        a1.plot(s, g("E").mean(1) / 16, color=c, lw=2, solid_capstyle="round", label=f"U/t = {U:g}")
        a1.plot([off, off + len(rows)], [r["exact"] / 16] * 2, color=INK2, lw=1.5, dashes=(4, 2.7))
        a1.annotate(f"exact {r['exact'] / 16:.4f}", (off + len(rows) / 2, r["exact"] / 16), xytext=(0, -13), textcoords="offset points", ha="center", color=INK2, fontsize=8.5)
        a2.plot(s, np.median(g("var"), 1), color=c, lw=2, label=f"U/t = {U:g}")
        rel = np.abs(g("rel").mean(1)); a3.plot(s, rel, color=c, lw=2, label=f"U/t = {U:g}")
        a3.plot(off + len(rows), abs(r["rel"]), "o", ms=8, color=c, mec="white", mew=2, clip_on=False, zorder=5)
        a3.annotate(f"final {abs(r['rel']):.1e}", (off + len(rows) / 2, 0.985), xycoords=("data", "axes fraction"), ha="center", va="top", color=INK2, fontsize=9)
        e = ext[st]; v, y = np.array(e["v"]), (np.array(e["e"]) - r["exact"]); xs = np.array([0, v.max() * 1.05])
        a4.plot(v, y, "o", ms=6, color=c, mec="white", mew=1, label=f"U/t = {U:g}"); a4.plot(xs, e["E0"] - r["exact"] + e["slope"] * xs, color=c, lw=2)
        off += len(rows); ticks.append(off)
    for a in (a1, a2, a3):
        for t in ticks[:-1]: a.axvline(t, color=GRID, lw=1)
        a.set_xlabel("optimization step (cumulative)"); a.set_xlim(0, off * 1.01)
    a1.set_title("Energy per site", loc="left", weight="bold"); a1.set_ylabel("E / (N t)"); a1.legend(frameon=False, loc="lower right"); a1.margins(y=0.12)
    a2.set_yscale("log"); a2.set_title("Local-energy variance (10-step median)", loc="left", weight="bold"); a2.set_ylabel("Var(E_loc) / t²"); a2.legend(frameon=False)
    a3.set_yscale("log"); a3.set_title("Relative error vs exact diagonalization", loc="left", weight="bold"); a3.set_ylabel("|E − E_exact| / |E_exact|"); a3.set_ylim(top=1.2); a3.text(0.01, 0.02, "Dips are noise: the 10-step average crossing the exact value.", transform=a3.transAxes, color=INK2, fontsize=8, bbox=dict(fc='white', ec='none', pad=1.5), zorder=6)
    a4.axhline(0, color=INK2, lw=1.5, dashes=(4, 2.7)); a4.annotate("exact = 0", (1, 0), xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points", ha="right", color=INK2, fontsize=8.5)
    a4.set_title("Variance extrapolation: inconclusive (|r| ≤ 0.25)", loc="left", weight="bold"); a4.set_xlabel("Var(E_loc) / t²"); a4.set_ylabel("(E − E_exact) / t"); a4.set_xlim(left=0); a4.legend(frameon=False, loc="upper right", ncols=3, bbox_to_anchor=(1, 1.0)); a4.set_ylim(top=0.0078)
    fig.suptitle("4×4 Hubbard model, half filling, periodic: neural quantum state vs exact", x=0.01, ha="left", fontsize=13, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(out); print("wrote", out)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--run", default="runs/main"); p.add_argument("--no-fidelity", action="store_true"); a = p.parse_args()
    # a resumed run can log a step twice: keep the last occurrence
    log = list({(r["stage"], r["kind"], r["step"]): r for r in map(json.loads, open(f"{a.run}/log.jsonl"))}.values())
    res = {r["stage"]: r for r in map(json.loads, open(f"{a.run}/results.jsonl"))}; ext, summ = {}, {}
    for st, U in STAGES:
        if st not in res: continue
        r = res[st]; ext[st] = e = extrapolate([x for x in log if x["stage"] == st and x["kind"] == "sr"])
        f = None if a.no_fidelity else fidelity(a.run, st, U)
        summ[st] = dict(**r, extrap=e, extrap_rel=(e["E0"] - r["exact"]) / abs(r["exact"]), fidelity=f)
        print(f"U={U:g}: E={r['E']:.5f}({r['err']:.5f}) exact={r['exact']:.5f} rel={r['rel']:.2e} var={r['var']:.4f} Rhat={r['rhat']:.4f} acc={r['acc']:.2f} | "
              f"extrap={e['E0']:.4f}({e['err']:.4f}) rel={summ[st]['extrap_rel']:+.1e} r={e['r']:.2f} reliable={e['reliable']} | F={f}")
    if os.path.exists("precise.json"):                       # high-statistics remeasurement (precise_eval.py) wins
        for st, q in json.load(open("precise.json")).items():
            summ[st]["precise"] = q; res[st] = dict(res[st], E=q["E"], err=q["err"], rel=q["rel"])
    json.dump(summ, open("summary.json", "w"), indent=1); figure(log, res, ext, "hubbard_4x4_convergence.png")


if __name__ == "__main__":
    main()
