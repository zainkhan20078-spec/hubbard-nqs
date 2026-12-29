"""Data, colours and figures for report_stripe.pdf / stripe_profiles.png. Reads only measured files; nothing is typed in by hand except LIT."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[_v] = "2"
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
F, AS = "report_assets/fonts/", "report_stripe_assets/"; os.makedirs(AS, exist_ok=True)
INK, INK2, GRID, AXIS, GREY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#8a8a8a"
COL = dict(ky2="#257de0", walls1="#f47230", ky0="#6a4ce2", pbc="#00b894", pin="#257de0")
MK = dict(ky2="o", walls1="s", ky0="^", pbc="D", pin="o")
LAB = dict(ky2="cylinder, ky = π", walls1="cylinder, ky = π, stripe start", ky0="cylinder, ky = 0", pbc="torus, ky = 0", pin="cylinder with edge field")
RUN = {k: f"runs/stripe_8x4_{'pbc' if k == 'pbc' else 'cyl_' + k}" for k in LAB}
for f_ in ("segoeui", "segoeuib"): fm.fontManager.addfont(F + f_ + ".ttf")
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .7, "axes.axisbelow": True,
                     "legend.frameon": False, "legend.fontsize": 8, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
Lx, Ly, N = 8, 4, 32
LIT = dict(zheng=(-0.767, .004), qin_xi=2.9)


def J(p):
    try: return json.load(open(p))
    except (OSError, ValueError): return None


def log(run):
    """One row per training step: steps repeated after a restart keep their last value."""
    d = {}
    for l in open(f"{run}/log.jsonl"):
        try: x = json.loads(l)
        except ValueError: continue
        d[x["stage"], x["kind"], x["step"]] = x
    return list(d.values())


EV = {k: J(f"{r}/eval.json") for k, r in RUN.items()}; FIN = {k: {int(float(u)): v for u, v in e["final"].items()} for k, e in EV.items()}; R8 = {k: v[8] for k, v in FIN.items()}
LOG = {k: log(r) for k, r in RUN.items()}
MORE = {k: J(f"{r}/pair_more.json") for k, r in RUN.items()}; MORE4 = J("runs/val_pairs_4x4/pair_more.json"); MORE4 = MORE4 if MORE4 and "kin_from_G" in MORE4 else None        # results from before the fix of 29 Dec are ignored
XP = J("exact_pairs_4x4.json")["pairs"]
ED = J("exact_4x4_doped.json"); V4 = {k: {int(float(u)): v for u, v in J(f"runs/{r}/eval.json")["final"].items()} for k, r in dict(old_ky2="stripe_val4x4_ky2", old_ky0="stripe_val4x4_ky0", new="abl_fast_gen").items()}
PREC = J("runs/precision_stripe.json")
XYs = [(x, y) for x in range(Lx) for y in range(Ly)]; eta = np.array([(-1.) ** (x + y) for x, y in XYs])


# ---------------------------------------------------------------- electrons without interaction, same lattices
def hop(pbc):
    H = np.zeros((N, N))
    for x, y in XYs:
        i = x * Ly + y; j = x * Ly + (y + 1) % Ly; H[i, j] = H[j, i] = -1
        if x + 1 < Lx or pbc: j = (x + 1) % Lx * Ly + y; H[i, j] = H[j, i] = -1
    return H


def free(pbc, n=14):
    e, v = np.linalg.eigh(hop(pbc)); ef = e[n - 1]; f = (e < ef - 1e-9) * 1.; s = abs(e - ef) < 1e-9; f[s] = (n - f.sum()) / s.sum(); G = (v * f) @ v.T
    C = (np.diag(np.diag(G)) - G * G) / 2; return dict(holes=1 - 2 * np.diag(G).reshape(Lx, Ly).mean(1), stag=(C * np.outer(eta, eta)).reshape(Lx, Ly, Lx, Ly).mean((1, 3)), SzSz=C, NN=4 * C)


def free_pin(h=.25):
    def den(s): v = np.linalg.eigh(hop(False) + np.diag(-h * s * eta * np.array([x == 0 for x, _ in XYs]) / 2))[1]; return (v[:, :14] ** 2).sum(1)
    u, d = den(1), den(-1); return (eta * (u - d) / 2).reshape(Lx, Ly).mean(1)


FR = {False: free(False), True: free(True)}
def fourier(C, piy):
    ph = np.exp(2j * np.pi * np.outer(np.arange(Lx), [x for x, _ in XYs]) / Lx) * ((-1.) ** np.array([y for _, y in XYs]) if piy else 1); return np.einsum("qi,ij,qj->q", ph, C, ph.conj()).real / N


def q_line(k, key, piy): r = R8[k]; return np.array(r[key]).reshape(Lx, Ly)[:, 2 if piy else 0], np.array(r[key + "_err"]).reshape(Lx, Ly)[:, 2 if piy else 0]
def by_distance(M, ring):
    out = []
    for d in range(Lx // 2 + 1 if ring else Lx): v = [M[x, (x + d) % Lx] for x in range(Lx) if ring or x + d < Lx]; out.append((np.mean(v), np.std(v)))
    return np.array(out)
def ratio(k): s, e = q_line(k, "Sq", 1); return s[3] / s[4], s[3] / s[4] * np.hypot(e[3] / s[3], e[4] / s[4])
def pin_profile(): r = R8["pin"]; return (eta * r["sz"]).reshape(Lx, Ly).mean(1), np.sqrt((np.array(r["sz_err"]).reshape(Lx, Ly) ** 2).sum(1)) / Ly


# ---------------------------------------------------------------- figures
def save(fig, name, dpi=200): fig.savefig(name if name.endswith("profiles.png") else AS + name, dpi=dpi, facecolor="white"); plt.close(fig)
C1 = np.arange(1, 9)


def ax_holes(ax, runs=("ky2", "walls1", "ky0", "pbc")):
    for k in runs: ax.plot(C1, R8[k]["hole_x"], color=COL[k], marker=MK[k], ms=5, lw=1.7, label=LAB[k])
    ax.plot(C1, FR[False]["holes"], color=GREY, lw=1.3, ls="--", label="cylinder, U = 0 (exact)"); ax.axhline(.125, color=INK2, lw=.8, ls=":")
    ax.set_xticks(C1); ax.set_ylim(0, .26); ax.set_xlabel("column x"); ax.set_ylabel("holes per site")


def ax_dist(ax):
    for k in ("ky2", "walls1", "ky0", "pbc"):
        a = by_distance(np.array(R8[k]["stag_col"]), k == "pbc") * 1e3; ax.plot(np.arange(1, len(a)), a[1:, 0], color=COL[k], marker=MK[k], ms=5, lw=1.7, label=LAB[k])
    a = by_distance(FR[False]["stag"], False) * 1e3; ax.plot(np.arange(1, 8), a[1:, 0], color=GREY, lw=1.3, ls="--", label="cylinder, U = 0 (exact)")
    ax.axhline(0, color=INK2, lw=.9); ax.set_xticks(range(1, 8)); ax.set_xlabel("distance between columns"); ax.set_ylabel("staggered spin correlation (10⁻³)")


def ax_pin(ax):
    m, e = pin_profile(); ax.axhline(0, color=INK2, lw=.9); ax.bar(C1, m, width=.62, color=np.where(m > 0, COL["ky2"], "#ec4647"))
    ax.plot(C1, free_pin(), color=GREY, lw=1.3, ls="--", marker=".", label="U = 0, same field (exact)"); ax.set_xticks(C1); ax.set_xlabel("column x (field on column 1 only)"); ax.set_ylabel("staggered spin per site"); ax.legend(loc="upper right")
    ax.set_ylim(-.27, .43)


QT, QX = ["0", "π/4", "π/2", "3π/4", "π"], np.arange(5)
def ax_q(ax, key, piy):
    for k in ("ky2", "walls1", "ky0", "pbc"): v, e = q_line(k, key, piy); ax.errorbar(QX, v[:5], e[:5], color=COL[k], marker=MK[k], ms=5, lw=1.7, label=LAB[k])
    k0 = 0 if piy else 1; ax.plot(QX[k0:], fourier(FR[True]["SzSz" if piy else "NN"], piy)[k0:5], color=GREY, lw=1.3, ls="--", label="torus, U = 0 (exact)"); ax.set_xticks(QX, QT); ax.set_xlabel("qx")
    ax.set_ylabel("spin structure factor S(qx, π)" if piy else "charge structure factor N(qx, 0)")


def pair_pts(d, kind, conn=True):
    """(distance, value, error) of the pair correlation, 1e-3; kind vv = rung-rung, vh = rung-leg."""
    s = "_conn" if conn else ""; out = [((v.get("vh_r", float(r) + .5) if kind == "vh" else float(r)), v[kind + s] * 1e3, v[f"{kind}{s}_err"] * 1e3) for r, v in d["pair"].items() if kind + s in v]; return np.array(out)


def ax_pair(ax, kind="vv"):
    ks = [k for k in ("ky2", "walls1", "ky0", "pbc") if MORE[k]]
    if not ks: ax.text(.5, .5, "PENDING: measurement still running", transform=ax.transAxes, ha="center", color="#8a3208"); ax.grid(False); ax.set_xticks([]); ax.set_yticks([]); return False
    for i, k in enumerate(ks): a = pair_pts(MORE[k], kind); ax.errorbar(a[:, 0] + (i - 1.5) * .07, a[:, 1], a[:, 2], color=COL[k], marker=MK[k], ms=5, lw=1.2, capsize=2, label=LAB[k])
    ax.axhline(0, color=INK2, lw=.9); ax.set_xlabel("distance between bonds (columns)"); ax.set_ylabel("connected pair correlation (10⁻³)"); return True


def profiles():
    fig, a = plt.subplots(2, 3, figsize=(13.2, 7.6)); fig.subplots_adjust(left=.055, right=.985, top=.835, bottom=.075, wspace=.24, hspace=.36)
    fig.text(.055, .955, "Hubbard model at 1/8 doping, U/t = 8, 8×4 sites, 4 holes", fontsize=15, weight="bold")
    fig.text(.055, .922, "Neural network wavefunction, 262,144 samples per state for panels 1 to 5, 20,480 to 24,576 for panel 6. Error bars are smaller than the markers where not visible.", fontsize=9.5, color=INK2)
    ax_holes(a[0, 0]); a[0, 0].set_title("1  Holes sit in the middle of the cylinder, torus is flat"); ax_dist(a[0, 1]); a[0, 1].set_title("2  Spin pattern changes sign with distance")
    ax_pin(a[0, 2]); a[0, 2].set_title("3  Edge field makes the spin flip visible"); ax_q(a[1, 0], "Sq", 1); a[1, 0].set_title("4  Spin peak at 3π/4 in all but the ky = 0 cylinder")
    ax_q(a[1, 1], "Nq", 0); a[1, 1].set_title("5  No separate charge peak at π/4 or π/2"); ax_pair(a[1, 2]); a[1, 2].set_title("6  Pairing between vertical bonds is weak")
    h, l = a[0, 0].get_legend_handles_labels(); l[-1] = "U = 0, exact (cylinder in 1 to 3, torus in 4 and 5)"; fig.legend(h, l, loc="upper left", bbox_to_anchor=(.05, .915), ncol=5, fontsize=9); save(fig, "stripe_profiles.png", 170)


DIV = LinearSegmentedColormap.from_list("d", ["#ec4647", "#efefef", "#257de0"])
def fig_heat():
    fig, ax = plt.subplots(1, 3, figsize=(6.7, 2.55), layout="constrained")
    for a, k in zip(ax, ("ky2", "ky0", "pbc")):
        M = np.array(R8[k]["stag_col"]) * 1e3; im = a.imshow(M, cmap=DIV, vmin=-30, vmax=30, origin="lower", extent=(.5, 8.5, .5, 8.5)); a.grid(False); a.set_title(LAB[k], fontsize=8.8); a.set_xticks((1, 4, 8)); a.set_yticks((1, 4, 8)); a.set_xlabel("column")
        for i in range(8):
            for j in range(8): a.text(j + 1, i + 1, f"{M[i, j]:.0f}".replace("-", "−"), ha="center", va="center", fontsize=5.6, color="white" if abs(M[i, j]) > 24 else INK)
    ax[0].set_ylabel("column"); fig.colorbar(im, ax=ax, shrink=.8, label="10⁻³", extend="max"); save(fig, "heat.png")


def fig_train():
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.6), layout="constrained")
    for k in ("ky2", "walls1", "ky0", "pbc"):
        q = [x for x in LOG[k] if x["stage"] == "C" and x["kind"] == "sr"]; w = 25; m = len(q) // w; g = lambda f, c: [f([x[c] for x in q[i * w:(i + 1) * w]]) for i in range(m)]; s = np.arange(m) * w + w / 2
        if k != "pbc": ax[0].plot(s, g(np.mean, "e"), color=COL[k], lw=1.6, label=LAB[k])
        ax[1].plot(s, np.array(g(np.median, "var")) / N, color=COL[k], lw=1.6, label=LAB[k])
    ax[0].set_ylabel("energy per site (t)"); ax[0].set_ylim(-.732, -.705); ax[1].set_ylabel("variance per site"); ax[1].axhline(.015, color=INK2, ls=":", lw=1); ax[1].text(790, .0158, "goal 0.015", fontsize=8, color=INK2, ha="right"); ax[1].set_ylim(0, .1)
    for a in ax: a.set_xlabel("MinSR step at U/t = 8")
    ax[1].legend(loc="upper right", fontsize=7.5); save(fig, "train.png")


def fig_pairs():
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.7), layout="constrained")
    for a, k, t in zip(ax, ("vv", "vh"), ("vertical with vertical bond", "vertical with horizontal bond")): ok = ax_pair(a, k); a.set_title(t)
    if ok: ax[1].set_ylabel(""); ax[0].legend(fontsize=7.2)
    save(fig, "pairs.png"); return ok


def fig_exact():
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.4), layout="constrained"); x4 = np.arange(1, 5); ex = 1 - np.array(ED["cyl_U8"]["n"]).reshape(4, 4).mean(1)
    ax[0].plot(x4, ex, color=INK, lw=1.4, marker="_", ms=16, label="exact"); ax[0].plot(x4, V4["new"][8]["hole_x"], "o", color=COL["ky2"], ms=6, label="network"); ax[0].set_ylim(.05, .2); ax[0].set_xticks(x4); ax[0].set_xlabel("column x"); ax[0].set_ylabel("holes per site"); ax[0].set_title("4×4 cylinder, holes"); ax[0].legend()
    for kd, c, m in (("vv", COL["ky2"], "o"), ("vh", COL["walls1"], "s")):
        e = [(float(k.split("_")[1]), v["conn"] * 1e3) for k, v in XP.items() if k.startswith(kd) and float(k.split("_")[1]) >= 1]; ax[1].plot(*zip(*e), "_", color=INK, ms=16, label="exact" if kd == "vv" else None)
        if MORE4: a = pair_pts(MORE4, kd); ax[1].errorbar(a[:, 0], a[:, 1], a[:, 2], fmt=m, color=c, ms=5, capsize=2, label=("vertical, vertical" if kd == "vv" else "vertical, horizontal"))
    for k, v in (J("runs/enum_pairs_4x4.json") or dict(net=dict(pairs={})))["net"]["pairs"].items():
        if float(k.split("_")[1]) >= 1: ax[1].plot(float(k.split("_")[1]) + .09, v["conn"] * 1e3, "D", mfc="white", mec=INK2, ms=4.5, label="network, no sampling" if k == "vv_1" else None)
    ax[1].axhline(0, color=INK2, lw=.9); ax[1].set_xlabel("distance (columns)"); ax[1].set_ylabel("connected pairs (10⁻³)"); ax[1].set_title("4×4 cylinder, pairing" + ("" if MORE4 else " (network pending)")); ax[1].legend(fontsize=7.5); save(fig, "exact.png")


if __name__ == "__main__":
    profiles(); fig_heat(); fig_train(); fig_exact(); fig_pairs()
    print("ratios", {k: np.round(ratio(k), 4) for k in ("ky2", "walls1", "ky0", "pbc")}); print("U=0 torus stag", np.round(by_distance(FR[True]["stag"], True)[:, 0] * 1e3, 2), "pin", np.round(pin_profile()[0], 3), np.round(free_pin(), 3))
    print("train e tail", {k: round(np.mean([x["e"] for x in LOG[k] if x["kind"] == "sr" and x["stage"] == "C"][-100:]), 5) for k in RUN}); print("hours", {k: round(sum(x["dt"] for x in LOG[k]) / 3600, 2) for k in RUN})
