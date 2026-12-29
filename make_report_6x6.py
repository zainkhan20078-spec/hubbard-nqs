"""Builds report_6x6.pdf and hubbard_6x6_results.png from the measured files (read-only; no jax, no netket).

    MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash -lc '~/report_env/bin/python make_report_6x6.py'

Doped results that are not on disk yet are shown as PENDING boxes; run the script again later to fill them in.
--doped / --doped-c4v / --outdir point the doped sections at other run folders (only for testing that code path).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[_v] = "1"
import argparse, glob, json, re, sys
sys.dont_write_bytecode = True
import numpy as np
from numpy.polynomial.legendre import legval
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, CondPageBreak

ap = argparse.ArgumentParser()
ap.add_argument("--doped", default="runs/hubbard_6x6_doped"); ap.add_argument("--doped-c4v", default="runs/hubbard_6x6_doped_c4v"); ap.add_argument("--outdir", default="."); ap.add_argument("--testlog", default="runs/test_model_6x6.log")
ARG = ap.parse_args()
OUT, PNG, AS = os.path.join(ARG.outdir, "report_6x6.pdf"), os.path.join(ARG.outdir, "hubbard_6x6_results.png"), os.path.join(ARG.outdir, "report_6x6_assets", "")
os.makedirs(AS, exist_ok=True)

# ---------------------------------------------------------------- numbers that are NOT in the data files
# LIT: published values, as recorded in notes_6x6.md (the Qin table was also read directly while writing this report).
LIT = {
    # Qin, Shi, Zhang, PRB 94, 085103 (arXiv:1605.09421), Table IV, 6x6 PBC, half filling. Totals for 36 sites: (value, error).
    "afqmc": {2: dict(E=(-41.457, .005), P=(12.522, .007), K=(-53.982, .004)), 4: dict(E=(-30.865, .009), P=(17.43, .01), K=(-48.230, .008)), 8: dict(E=(-19.00, .02), P=(15.51, .02), K=(-34.51, .02))},
    "cpmc": (-0.7272, .0005),            # per site, (16,16) U=8, cond-mat/9809040 (constrained path: approximate, not a bound)
    "tdl": [("AFQMC", "−0.766(1)"), ("DMRG", "−0.759(4)"), ("DMET", "−0.749(7)"), ("FN", "−0.749(2)")],   # LeBlanc et al., arXiv:1505.02290, n=0.875, U=8
    "huang": -0.5268,                    # arXiv:2609.26544, Deep BF, 6x6 PBC half filling U=8, per site, no error bar printed
    "zhou": {2: .0009, 4: .0023, 8: .0044},   # arXiv:2606.00924, Table 1, K=1, relative errors vs AFQMC
}
# NOTES: facts that exist only in notes_6x6.md (not saved to a data file).
NOTES = dict(netket_hops=288, mirror_sum="2×10<super>−6</super>", mirror_corr=(0.9988, 0.9992), viewer_step_s=5.0)

U3, N = (2, 4, 8), 36
PI21 = 3 * 6 + 3
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
UC = {2: "#257de0", 4: "#f47230", 8: "#00b894"}                                   # same U = same colour everywhere
DARK = {2: "#0e3d7e", 4: "#8a3208", 8: "#00543f"}

F = "report_assets/fonts/"
for n_, f_ in (("S", "segoeui"), ("SB", "segoeuib"), ("SI", "segoeuii"), ("M", "consola")): pdfmetrics.registerFont(TTFont(n_, F + f_ + ".ttf"))
pdfmetrics.registerFontFamily("S", normal="S", bold="SB", italic="SI", boldItalic="SB")
for f_ in ("segoeui", "segoeuib"): fm.fontManager.addfont(F + f_ + ".ttf")
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .7, "axes.axisbelow": True,
                     "legend.frameon": False, "legend.fontsize": 8, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})

# ---------------------------------------------------------------- data
def J(p):
    try: return json.load(open(p))
    except (OSError, ValueError): return None


def JL(p):
    out = []
    if os.path.exists(p):
        for line in open(p):
            try: out.append(json.loads(line))
            except ValueError: pass                                               # half-written last line of a running job
    return out


RUNS = ["val_4x4_bloch", "hubbard_6x6_hf", "p6_control", "p6_shift", "p6_big", "p6_spin", "p6_both", "d6_one", "d6_plus", "d6_minus",
        "c4v_none", "c4v_M-", "c4v_M+", "c4v_A2", "c4v_B1", "hubbard_6x6_hf2"]
LOG = {r: JL(f"runs/{r}/log.jsonl") for r in RUNS}
EV = {r: J(f"runs/{r}/eval.json") for r in RUNS}
SPIN = {r: J(f"runs/{r}/spin.json") or {} for r in RUNS}
CFG = {r: J(f"runs/{r}/config.json") for r in RUNS}
for key, path in (("doped", ARG.doped), ("doped_c4v", ARG.doped_c4v)):
    LOG[key], EV[key], SPIN[key], CFG[key] = JL(f"{path}/log.jsonl"), J(f"{path}/eval.json"), J(f"{path}/spin.json") or {}, J(f"{path}/config.json")
SHELL = J("shell_6x6.json"); BENCH = [json.loads(l) for l in open("bench_6x6.jsonl")]; ED = J("exact_energies.json"); OLD44 = J("precise.json")
LOCK = dict(l.strip().split("==") for l in open("requirements.lock.txt") if "==" in l)

FIN = {r: {int(float(k)): v for k, v in (EV[r] or {}).get("final", {}).items()} for r in EV}
HF, HF1, POL = FIN["hubbard_6x6_hf2"], FIN["hubbard_6x6_hf"], FIN["p6_both"][8]
DOP, DC4 = FIN["doped"], FIN["doped_c4v"]
EXTR = {r: {int(float(k)): v for k, v in (EV[r] or {}).get("extrap", {}).items()} for r in EV}

PENDING = []
def missing():
    for U in U3:
        if U not in DOP: PENDING.append(f"doped main run: eval.json measurement at U={U}")
        if f"stage{'ABC'[U3.index(U)]}_sr" not in SPIN["doped"]: PENDING.append(f"doped main run: spin.json (total spin) at U={U}")
    if 8 not in DC4: PENDING.append("doped C4v stage: eval.json measurement at U=8")
missing()

# ---------------------------------------------------------------- number formatting
neg = lambda s: str(s).replace("-", "−")
fx = lambda v, d=4: neg(f"{v:.{d}f}")
par = lambda v, e, d: neg(f"{v:.{d}f}({max(1, round(abs(e) * 10 ** d))})")           # -1.151308(14)
def sci(v, d=1):
    m, e = f"{v:.{d}e}".split("e"); return neg(f"{m}×10<super>{int(e)}</super>")
esite = lambda r, d=6: par(r["E"] / N, r["err"] / N, d)
rel = lambda r, U: (r["E"] - LIT["afqmc"][U]["E"][0]) / abs(LIT["afqmc"][U]["E"][0])
nsig = lambda r, U: (r["E"] - LIT["afqmc"][U]["E"][0]) / LIT["afqmc"][U]["E"][1]
pct = lambda v, k=2: f"{100 * v:.{k}f}%"
train_min = lambda r: sum(x["dt"] for x in LOG[r]) / 60
vram = lambda r: max(x["vram"] for x in LOG[r])
med_dt = lambda r: float(np.median([x["dt"] for x in LOG[r]]))
med_u8 = lambda r: float(np.median([x["dt"] for x in LOG[r] if x["stage"] == "C"]))


def blocked(vals, nb=5):
    v = np.asarray(vals, float); w = len(v) // nb; b = v[-w * nb:].reshape(nb, w).mean(1); return float(b.mean()), float(b.std(ddof=1) / nb ** .5)


def sr_rows(run, stage): return [x for x in LOG[run] if x["stage"] == stage and x["kind"] == "sr"]
def extr_sigma(run, U):
    x = EXTR[run][U]; a, ae = LIT["afqmc"][U]["E"]; d = x["E0"] - a; return d / N, d / (x["err"] ** 2 + x["sys"] ** 2 + ae ** 2) ** .5


# ---- optimiser variants (half filling, U=8, 150 steps each)
OPT = [("p6_control", "control", "lr 0.03, damping 1e-3, 2,048 samples"), ("p6_shift", "more damping", "damping 1e-2"), ("p6_big", "more samples", "8,192 samples, 256 chains"),
       ("p6_spin", "spin penalty", "penalty 0.1 S², damping 1e-3"), ("p6_both", "damping + penalty", "damping 1e-2 and penalty 0.1 S²")]
OP = {}
for r, *_ in OPT:
    q = LOG[r][-40:]; m, se = blocked([x["e"] for x in q]); s2 = SPIN[r].get("stageC_sr")
    tr = [x["S2"] for x in q if x.get("S2") is not None]
    OP[r] = dict(E=m, err=se, var=float(np.median([x["var"] for x in q])) / N, S2=s2["S2"] if s2 else float(np.mean(tr)), S2e=s2["err"] if s2 else None,
                 Spipi=s2["Spipi"] if s2 else None, src="4,096-configuration check" if s2 else "mean of training estimates")
def vs_ctl(r):
    c, o = OP["p6_control"], OP[r]; return o["E"] - c["E"], (o["err"] ** 2 + c["err"] ** 2) ** .5

# ---- doped starting-point trials
TRIAL = [("d6_one", "same filling in both determinants", 0), ("d6_plus", "second determinant on the other pair, weight +1", 1), ("d6_minus", "other pair, weight −1", -1)]
TR = {}
for r, *_ in TRIAL:
    q = [x for x in LOG[r] if x["stage"] == "C"][-50:]; m, se = blocked([x["e"] for x in q]); TR[r] = dict(E=m, err=se, spin=SPIN[r]["stageC_sr"], c4v=J(f"runs/{r}/c4v.json"), irr=J(f"runs/{r}/irrep_energy.json"))
C4V = [("c4v_none", "none", "no projection"), ("c4v_M-", "M−", "one mirror, odd (×2 cost)"), ("c4v_M+", "M+", "one mirror, even (×2 cost)"), ("c4v_A2", "A2", "all 8 operations"), ("c4v_B1", "B1", "all 8 operations")]


def vs_plain(r, key="E", ek="err", div=N):
    a, b = FIN["c4v_none"][8], FIN[r][8]; return (b[key] - a[key]) / div, (a[ek] ** 2 + b[ek] ** 2) ** .5 / div


# ---- shell numbers
def shell_weights():
    c2 = np.array(SHELL["hf"]["afm_spin_weights"]); M = len(c2) - 1; P = lambda s, c: legval(c, np.eye(M + 1)[s]); out = []
    for cs, ws in (([3 ** -.5], [1.]), ([0.0, 0.6 ** .5], [4 / 9, 5 / 9])):
        w = np.array([c2[s] * sum(wi * P(s, ci) for ci, wi in zip(cs, ws)) ** 2 * (s % 2 == 0) for s in range(M + 1)]); out.append(w / w.sum())
    return c2, out


C2W, (ONE_ANGLE, TWO_ANGLE) = shell_weights()

# ---- stripe / charge-order assessment from S(q) and N(q) on the 6x6 momentum grid (all wording follows the data)
QNAME = {0: "0", 1: "π/3", 2: "2π/3", 3: "π", 4: "−2π/3", 5: "−π/3"}
def qname(i, j): return f"({QNAME[i]}, {QNAME[j]})"
def orbit(i, j): return {(a % 6, b % 6) for x, y in ((i, j), (j, i)) for a in (x, -x) for b in (y, -y)}


def peaks(v, e):
    """Local maxima (8 neighbours, symmetry partners ignored, q = 0 excluded), largest first:
    (value, i, j, excess over the highest neighbour in combined errors, ratio to the mean of the 4 nearest)."""
    a, ea, out = np.array(v).reshape(6, 6), np.array(e).reshape(6, 6), []
    for i in range(6):
        for j in range(6):
            nb = [((i + di) % 6, (j + dj) % 6) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)]
            nb = [q for q in nb if q not in orbit(i, j)]; top = max(nb, key=lambda q: a[q])
            if (i, j) != (0, 0) and a[i, j] > a[top]:
                four = np.mean([a[(i + 1) % 6, j], a[(i - 1) % 6, j], a[i, (j + 1) % 6], a[i, (j - 1) % 6]])
                out.append((float(a[i, j]), i, j, float((a[i, j] - a[top]) / (np.hypot(ea[i, j], ea[top]) + 1e-12)), float(a[i, j] / four)))
    return sorted(out, reverse=True)


SHARP = 1.25                                            # rule of thumb for this report: a peak is "sharp" above this ratio


def assess(r):
    sq, se = np.array(r["Sq"]).reshape(6, 6), np.array(r["Sq_err"]).reshape(6, 6); i, j = divmod(int(sq.argmax()), 6)
    shifted = (i, j) != (3, 3) and sq[i, j] - sq[3, 3] > 2 * np.hypot(se[i, j], se[3, 3])
    s_at = qname(i, j) if shifted else qname(3, 3)
    P = peaks(r["Nq"], r["Nq_err"]); other = []; seen = set()
    for v, a, b, z, ratio in P:
        if (a, b) != (3, 3) and z > 2 and (a, b) not in seen: other.append((v, a, b, z, ratio)); seen |= orbit(a, b)
    pp_sharp = any((a, b) == (3, 3) and z > 2 and ratio > SHARP for v, a, b, z, ratio in P)
    n_txt = ", ".join(qname(a, b) + (" (and its symmetry partners)" if len(orbit(a, b)) > 1 else "") + (", sharp" if ratio > SHARP else ", broad") for v, a, b, z, ratio in other[:2])
    if other and shifted: verdict = f"both signs are present: the spin peak sits at {s_at} and N(q) has a separate maximum at {n_txt}. On a 6×6 grid this is a candidate pattern, not proof of stripes"
    elif other: verdict = f"only one of the two signs is present: N(q) has a separate maximum at {n_txt}, while the spin peak stays at (π, π)"
    elif shifted: verdict = f"only one of the two signs is present: the spin peak sits at {s_at} and not at (π, π), with no separate maximum in N(q) away from (π, π)"
    else: verdict = "no sign seen on this grid: no momentum beats (π, π) in S(q) by more than the errors, and N(q) has no separate maximum away from (π, π)"
    if pp_sharp: verdict += ". N(q) also has a sharp maximum at (π, π), which is a chessboard-like charge signal and not a stripe one"
    return dict(verdict=verdict, shifted=shifted, s_at=s_at, peaks=P)


def chi2_sf(x, k):
    from math import erfc, exp, sqrt, pi, factorial
    if k % 2 == 0: return exp(-x / 2) * sum((x / 2) ** m / factorial(m) for m in range(k // 2))
    term, tot = 1.0, 1.0
    for m in range(1, (k - 1) // 2): term *= x / (2 * m + 1); tot += term
    return erfc(sqrt(x / 2)) + sqrt(2 * x / pi) * exp(-x / 2) * tot


DIAG = [(i, j) for i in (1, 2) for j in (1, 2)]          # independent (q, q) against (q, -q) pairs on 6x6


def diag_test(r, key):
    """Largest difference a[i,j] - a[i,-j], in combined errors, plus chi2 over the four independent pairs."""
    a, e = np.array(r[key]).reshape(6, 6), np.array(r[key + "_err"]).reshape(6, 6); out = []
    for i, j in DIAG:
        k = (-j) % 6; u, v = float(a[i, j]), float(a[i, k]); out.append((abs(u - v) / float(np.hypot(e[i, j], e[i, k])), i, j, k, u, v, abs(u - v) / min(u, v)))
    chi = sum(o[0] ** 2 for o in out); return dict(top=max(out), chi2=chi, p=chi2_sf(chi, len(out)), rel=max(o[6] for o in out))


def xy_test(r, key):
    """x against y. For a state with |psi|^2 symmetric under x<->y this must be noise, so it checks the error bars."""
    a, e = np.array(r[key]).reshape(6, 6), np.array(r[key + "_err"]).reshape(6, 6); seen, z = set(), []
    for i in range(6):
        for j in range(6):
            p_, q_ = (i, j), (j, i); m = lambda t: (-t[0] % 6, -t[1] % 6)
            keys = frozenset([frozenset([p_, m(p_)]), frozenset([q_, m(q_)])])
            if len(keys) == 1 or keys in seen: continue
            seen.add(keys); z.append(float(abs(a[p_] - a[q_]) / np.hypot(e[p_], e[q_])))
    chi = sum(v * v for v in z); return dict(n=len(z), chi2=chi, p=chi2_sf(chi, len(z)), top=max(z))


def doped_loo():
    """Which point moves the doped U = 8 line most: (name, intercept without it, intercept with all), per site."""
    x = EXTR["doped"].get(8)
    if not x or not x.get("loo"): return None
    names = ["the final state"] + [k for k, v in EV["doped"]["snaps"].items() if v["stage"] == "C"]
    d = [abs(v - x["E0"]) for v in x["loo"]]; i = int(np.argmax(d)); return names[i], x["loo"][i] / N, x["E0"] / N


def err_factor():
    if 8 not in DC4: return 1.0
    t = xy_test(DC4[8], "Sq"); return max(1.0, (t["chi2"] / t["n"]) ** .5)


# ================================================================ figures
def save(fig, name, dpi=200):
    fig.savefig(AS + name if "/" not in name else name, dpi=dpi); plt.close(fig)


def fig_levels():
    fig, ax = plt.subplots(figsize=(6.7, 2.3), layout="constrained")
    e = [l[0] for l in SHELL["levels"]]; g = [l[1] for l in SHELL["levels"]]
    ax.bar(e, g, width=.34, color=["#8a8a8a" if x < -.5 else ("#cfcfcf" if x > .5 else "#6a4ce2") for x in e])
    for x, y in zip(e, g): ax.annotate(str(y), (x, y), ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(e, [neg(f"{x:+.0f}") if x else "0" for x in e]); ax.set_ylim(0, 13); ax.grid(axis="x", visible=False)
    ax.set_xlabel("single-electron energy at U = 0 (units of t)"); ax.set_ylabel("orbitals per spin")
    ax.text(-4.3, 11.4, "grey: full below the open shell (13 per spin)", fontsize=8.5, color=INK2)
    ax.text(.45, 9.3, "violet: 10 orbitals at zero energy,\n5 filled at (18,18), 3 at (16,16)", fontsize=8.5)
    save(fig, "levels.png")


def fig_stall():
    fig, axs = plt.subplots(1, 3, figsize=(6.7, 2.2), layout="constrained")
    for ax, U, st in zip(axs, U3, "ABC"):
        for run, ls, lab, col in (("hubbard_6x6_hf", "-", "first run", UC[U]), ("hubbard_6x6_hf2", "--", "corrected run", DARK[U])):
            q = sr_rows(run, st); w = 50; m = len(q) // w
            y = [(np.mean([x["e"] for x in q[i * w:(i + 1) * w]]) - LIT["afqmc"][U]["E"][0] / N) * 1000 for i in range(m)]
            ax.plot(np.arange(m) * w + w / 2, y, color=col, ls=ls, lw=1.6, label=lab)
        ax.axhline(0, color=INK2, lw=1, ls=":"); ax.set_title(f"U/t = {U}"); ax.set_xlabel("MinSR step in stage"); ax.set_ylim(*{2: (-.1, 1.2), 4: (-.3, 3), 8: (-.5, 5)}[U])
    axs[0].set_ylabel("energy − AFQMC (10⁻³ t per site)"); axs[0].legend(loc="upper right")
    save(fig, "stall.png")


def spin_series(run, U):
    pts = []
    for k, v in SPIN[run].items():
        if v["U"] != U: continue
        m = re.match(r"snap_._(\d+)", k)
        step = int(m.group(1)) if m else (0 if k.endswith("adam") else len(sr_rows(run, "ABC"[U3.index(U)])))
        pts.append((step, v["S2"], v["err"], v["Spipi"], v["Spipi_err"]))
    return np.array(sorted(pts))


def fig_spin():
    fig, axs = plt.subplots(2, 3, figsize=(6.7, 3.7), layout="constrained", sharex="col")
    for j, U in enumerate(U3):
        for run, mk, ls, lab in (("hubbard_6x6_hf", "o", "-", "first run"), ("hubbard_6x6_hf2", "s", "--", "corrected run")):
            a = spin_series(run, U)
            for i, (c, e) in enumerate(((1, 2), (3, 4))):
                axs[i, j].errorbar(a[:, 0], a[:, c], a[:, e], color=UC[U], marker=mk, ms=5, ls=ls, lw=1.4, capsize=2, mfc=UC[U] if mk == "o" else "white", label=lab)
        axs[0, j].set_title(f"U/t = {U}"); axs[1, j].set_xlabel("MinSR step in stage"); axs[0, j].set_ylim(-.03, .65)
    axs[0, 0].set_ylabel("total spin S² (exact: 0)"); axs[1, 0].set_ylabel("S(π,π)"); axs[0, 0].legend(loc="upper left")
    save(fig, "spin.png")


def fig_opt():
    fig, axs = plt.subplots(1, 2, figsize=(6.7, 2.3), layout="constrained", sharey=True)
    y = np.arange(len(OPT))[::-1]
    axs[0].errorbar([OP[r]["E"] for r, *_ in OPT], y, xerr=[OP[r]["err"] for r, *_ in OPT], fmt="o", color=UC[8], ms=7, capsize=3)
    axs[0].set_yticks(y, [o[1] for o in OPT], color=INK); axs[0].set_xlabel("energy per site, last 40 training steps (t)")
    axs[0].xaxis.set_major_locator(plt.MaxNLocator(4))
    axs[1].errorbar([OP[r]["S2"] for r, *_ in OPT], y, xerr=[OP[r]["S2e"] or 0 for r, *_ in OPT], fmt="o", color=UC[8], ms=7, capsize=3)
    axs[1].set_xlabel("total spin S² after 150 steps"); axs[1].set_xlim(left=-.02)
    for ax in axs: ax.grid(axis="y", visible=False)
    save(fig, "opt.png")


def extrap_points(run, U):
    st = "ABC"[U3.index(U)]; E = EV[run]; pts = [FIN[run][U]] + [v for k, v in E["snaps"].items() if v["stage"] == st]; return pts


def fig_fits():
    fig, axs = plt.subplots(2, 3, figsize=(6.7, 3.9), layout="constrained")
    for i, (run, lab) in enumerate((("hubbard_6x6_hf", "first run"), ("hubbard_6x6_hf2", "corrected run"))):
        for j, U in enumerate(U3):
            ax = axs[i, j]; pts = extrap_points(run, U); x = EXTR[run][U]; a, ae = LIT["afqmc"][U]["E"]
            v = np.array([p["var"] for p in pts]) / N
            ax.errorbar(v, [p["E"] / N for p in pts], [p["err"] / N for p in pts], fmt="o", color=UC[U], ms=5, capsize=2)
            xs = np.array([0, v.max() * 1.05]); ax.plot(xs, (x["E0"] + x["slope"] * xs * N) / N, color=UC[U], lw=1.4)
            ax.axhspan((a - ae) / N, (a + ae) / N, color="#bbbbbb", alpha=.45, lw=0); ax.axhline(a / N, color=INK2, lw=1, ls="--")
            ax.errorbar([0], [x["E0"] / N], [x["err"] / N], fmt="D", color=INK, ms=4.5, capsize=2)
            ax.set_xlim(-v.max() * .05, v.max() * 1.1); ax.set_title(f"U/t = {U}, {lab}", fontsize=8.5); ax.tick_params(labelsize=7.5)
            ax.xaxis.set_major_locator(plt.MaxNLocator(3)); ax.yaxis.set_major_locator(plt.MaxNLocator(4)); ax.ticklabel_format(axis="y", useOffset=False)
    for ax in axs[1]: ax.set_xlabel("variance / N")
    for ax in axs[:, 0]: ax.set_ylabel("energy per site (t)")
    save(fig, "fits.png")


def ramp(U): return LinearSegmentedColormap.from_list(f"u{U}", ["#f7f9fa", UC[U], DARK[U]])
QM = [-2, -1, 0, 1, 2, 3]
QL = ["−2π/3", "−π/3", "0", "π/3", "2π/3", "π"]
def qgrid(v): a = np.array(v).reshape(6, 6); return a[np.ix_([m % 6 for m in QM], [m % 6 for m in QM])]


def heat(ax, v, U, title, label=True):
    a = qgrid(v); im = ax.imshow(a.T, origin="lower", cmap=ramp(U), vmin=0); ax.grid(False)
    ax.set_xticks(range(6), QL, fontsize=6.5); ax.set_yticks(range(6), QL, fontsize=6.5); ax.set_title(title, fontsize=8.5)
    if label: ax.set_xlabel("qx", fontsize=8, labelpad=1); ax.set_ylabel("qy", fontsize=8, labelpad=0)
    for s in ax.spines.values(): s.set_visible(False)
    cb = ax.figure.colorbar(im, ax=ax, shrink=.82, pad=.03); cb.ax.tick_params(labelsize=6.5); cb.outline.set_visible(False); cb.locator = matplotlib.ticker.MaxNLocator(4); cb.update_ticks()


def fig_maps(fin, name):
    us = [U for U in U3 if U in fin]
    fig, axs = plt.subplots(2, len(us), figsize=(6.7 * max(len(us), 1.5) / 3, 4.1), layout="constrained", squeeze=False)
    for j, U in enumerate(us):
        heat(axs[0, j], fin[U]["Sq"], U, f"S(q), spin, U/t = {U}"); heat(axs[1, j], fin[U]["Nq"], U, f"N(q), charge, U/t = {U}")
    save(fig, name)


def corr_by_distance(v, stagger=True):
    a = np.array(v).reshape(6, 6); d = {}
    for x in range(6):
        for y in range(6):
            mx, my = min(x, 6 - x), min(y, 6 - y); k = (max(mx, my), min(mx, my)); d.setdefault(k, []).append(a[x, y] * ((-1) ** (x + y) if stagger else 1))
    ks = sorted(d, key=lambda k: (k[0] ** 2 + k[1] ** 2)); return ks, np.array([np.mean(d[k]) for k in ks])


def fig_corr():
    fig, ax = plt.subplots(figsize=(6.7, 2.5), layout="constrained")
    for U, mk in zip(U3, "osD"):
        ks, y = corr_by_distance(HF[U]["spin_corr"]); ax.plot(range(1, len(ks)), y[1:], marker=mk, color=UC[U], lw=1.8, ms=6, label=f"U/t = {U}")
    ax.set_xticks(range(1, len(ks)), [f"({a},{b})" for a, b in ks[1:]]); ax.axhline(0, color=INK2, lw=1); ax.set_xlabel("separation between the two sites (steps in x, steps in y)")
    ax.set_ylabel("staggered C(r) = (−1)ˣ⁺ʸ C(r)"); ax.legend(ncols=3)
    save(fig, "corr.png")


def fig_c4v():
    fig, axs = plt.subplots(1, 2, figsize=(6.7, 2.2), layout="constrained", sharey=True); y = np.arange(len(C4V))[::-1]
    for ax, key, ek, lab in ((axs[0], "E", "err", "energy per site (t)"), (axs[1], "var", "var_err", "variance / N")):
        ax.errorbar([FIN[r][8][key] / N for r, *_ in C4V], y, xerr=[FIN[r][8][ek] / N for r, *_ in C4V], fmt="o", color=UC[8], ms=7, capsize=3)
        ax.set_xlabel(lab); ax.grid(axis="y", visible=False); ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    axs[0].set_yticks(y, [c[1] for c in C4V], color=INK)
    save(fig, "c4v.png")


def fig_doped_train():
    fig, axs = plt.subplots(2, 3, figsize=(6.7, 3.3), layout="constrained")
    for j, (U, st) in enumerate(zip(U3, "ABC")):
        q = [x for x in LOG["doped"] if x["stage"] == st]; w = 10
        axs[0, j].set_title(f"U/t = {U}")
        for i, key in enumerate(("e", "var")):
            ax = axs[i, j]; m = len(q) // w
            if m:
                v = np.array([x[key] for x in q[:m * w]]).reshape(m, w); yy = v.mean(1) if key == "e" else np.median(v, 1) / N
                ax.plot(np.arange(m) * w + w / 2, yy, color=UC[U], lw=1.5)
                if key == "e": ax.set_ylim(yy[-1] - .006, yy[-1] + .02)
                else: ax.set_yscale("log")
            else: ax.set_xticks([]); ax.set_yticks([]); ax.text(.5, .5, "not started", ha="center", va="center", transform=ax.transAxes, color=INK2)
            ax.tick_params(labelsize=7.5)
        axs[1, j].set_xlabel("training step in stage")
    axs[0, 0].set_ylabel("energy per site (t)"); axs[1, 0].set_ylabel("variance / N")
    save(fig, "doped_train.png")


def fig_overview():
    ratios = [1, 1, 1] + ([1, 1, 1, 1] if 8 in DOP and 8 in DC4 else [1, .12])
    fig, axs = plt.subplots(len(ratios), 2, figsize=(10, 3.4 * sum(ratios)), layout="constrained", gridspec_kw=dict(height_ratios=ratios))
    a = axs[0, 0]
    for U, st in zip(U3, "ABC"):
        q = sr_rows("hubbard_6x6_hf2", st); w = 25; m = len(q) // w
        y = [(np.mean([x["e"] for x in q[i * w:(i + 1) * w]]) - LIT["afqmc"][U]["E"][0] / N) * 1000 for i in range(m)]
        a.plot(np.arange(m) * w + w / 2, y, color=UC[U], lw=1.8, label=f"U/t = {U}")
    a.axhline(0, color=INK2, lw=1, ls="--"); a.set_ylim(-.5, 4); a.legend(); a.set_title("Training convergence, corrected half-filled run")
    a.set_xlabel("MinSR step in stage"); a.set_ylabel("energy − AFQMC (10⁻³ t per site), 25-step means")
    a = axs[0, 1]
    for U, mk in zip(U3, "osD"):
        pts = extrap_points("hubbard_6x6_hf2", U); x = EXTR["hubbard_6x6_hf2"][U]; ref = LIT["afqmc"][U]["E"][0]; v = np.array([p["var"] for p in pts]) / N
        a.errorbar(v, [(p["E"] - ref) / N * 1000 for p in pts], [p["err"] / N * 1000 for p in pts], fmt=mk, color=UC[U], ms=5, capsize=2, label=f"U/t = {U}")
        xs = np.array([0, v.max()]); a.plot(xs, (x["E0"] + x["slope"] * xs * N - ref) / N * 1000, color=UC[U], lw=1.4)
        a.errorbar([0], [(x["E0"] - ref) / N * 1000], [(x["err"] ** 2 + x["sys"] ** 2) ** .5 / N * 1000], fmt=mk, mfc="white", color=UC[U], ms=7, capsize=3)
    a.axhline(0, color=INK2, lw=1, ls="--"); a.set_title("Energy vs variance, with linear extrapolation"); a.set_xlabel("variance / N"); a.set_ylabel("energy − AFQMC (10⁻³ t per site)"); a.legend()
    a = axs[1, 0]; x = np.arange(3)
    for i, U in enumerate(U3):
        a.plot(i - .18, rel(HF1[U], U), "o", mfc="white", mec=UC[U], mew=2, ms=8); a.errorbar(i, rel(HF[U], U), HF[U]["err"] / abs(LIT["afqmc"][U]["E"][0]), fmt="o", color=UC[U], ms=8)
        a.plot(i + .18, LIT["zhou"][U], "x", color=INK, ms=8, mew=1.6)
        e = LIT["afqmc"][U]["E"]; a.fill_between([i - .35, i + .35], -e[1] / abs(e[0]), e[1] / abs(e[0]), color="#bbbbbb", alpha=.5, lw=0)
    for mk, lab, mfc in (("o", "first run (failed)", "white"), ("o", "corrected run", INK2), ("x", "Zhou et al. K=1 (published)", INK)):
        a.plot([], [], mk, color=INK2, mfc=mfc, ls="", label=lab)
    a.axhline(0, color=INK2, lw=1); a.set_yscale("symlog", linthresh=5e-4); a.set_yticks([-1e-3, -5e-4, 0, 5e-4, 1e-3, 3e-3, 5e-3], ["−1e−3", "−5e−4", "0", "5e−4", "1e−3", "3e−3", "5e−3"]); a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator()); a.set_ylim(-1.3e-3, 7e-3)
    a.set_xticks(x, [f"U/t = {U}" for U in U3]); a.set_title("Relative energy error against AFQMC (grey: AFQMC error)"); a.set_ylabel("(E − E_AFQMC) / |E_AFQMC|\nsymmetric-log scale, linear within ±5e−4"); a.legend(loc="upper left")
    a = axs[1, 1]
    for i, U in enumerate(U3):
        a.errorbar(i, HF[U]["docc"], HF[U]["docc_err"], fmt="o", color=UC[U], ms=8, capsize=3)
        a.plot(i, LIT["afqmc"][U]["P"][0] / (U * N), "_", color=INK, ms=24, mew=1.8)
        a.plot(i - .18, HF1[U]["docc"], "o", mfc="white", mec=UC[U], mew=2, ms=7)
    a.plot([], [], "_", color=INK, ms=14, label="AFQMC"); a.plot([], [], "o", color=INK2, ls="", label="corrected run"); a.plot([], [], "o", color=INK2, mfc="white", ls="", label="first run"); a.legend()
    a.set_xticks(x, [f"U/t = {U}" for U in U3]); a.set_title("Double occupancy against literature"); a.set_ylabel("fraction of doubly occupied sites")
    a = axs[2, 0]
    for U, mk in zip(U3, "osD"):
        for run, ls, mfc in (("hubbard_6x6_hf", ":", "white"), ("hubbard_6x6_hf2", "-", UC[U])):
            s = spin_series(run, U); a.errorbar(s[:, 0], s[:, 1], s[:, 2], color=UC[U], marker=mk, ls=ls, mfc=mfc, ms=5, lw=1.4, capsize=2, label=f"U/t = {U}, {'first' if ls == ':' else 'corrected'}")
    a.set_title("Spin contamination, first and corrected run"); a.set_xlabel("MinSR step in stage"); a.set_ylabel("total spin S² (exact: 0)"); a.legend(ncols=2, loc="upper center", fontsize=7); a.set_ylim(-.03, 1.02); a.set_yticks([0, .1, .2, .3, .4, .5, .6])
    a = axs[2, 1]
    for i, U in enumerate(U3):
        a.errorbar(i - .1, HF1[U]["Sq"][PI21], HF1[U]["Sq_err"][PI21], fmt="o", mfc="white", color=UC[U], ms=8, capsize=3)
        a.errorbar(i + .1, HF[U]["Sq"][PI21], HF[U]["Sq_err"][PI21], fmt="o", color=UC[U], ms=8, capsize=3)
    a.plot([], [], "o", color=INK2, mfc="white", ls="", label="half filling, first run"); a.plot([], [], "o", color=INK2, ls="", label="half filling, corrected run")
    for i, U in enumerate(U3):
        if U in DOP: a.errorbar(i + .28, DOP[U]["Sq"][PI21], DOP[U]["Sq_err"][PI21], fmt="s", color=UC[U], mec=INK, ms=8, capsize=3)
    if DOP: a.plot([], [], "s", color=INK2, mec=INK, ls="", label="doped (16,16)")
    a.legend(); a.set_xticks(x, [f"U/t = {U}" for U in U3]); a.set_title("S(π,π): antiferromagnetic strength (no published value found)"); a.set_ylabel("S(π,π)"); a.set_ylim(0, 2.6)
    if 8 in DOP and 8 in DC4:
        a = axs[3, 0]
        for U, mk, st_ in zip(U3, "osD", "ABC"):
            if U not in DOP: continue
            pts = extrap_points("doped", U); x_ = EXTR["doped"][U]; ref = DOP[U]["E"]; v = np.array([p["var"] for p in pts]) / N
            a.errorbar(v, [(p["E"] - ref) / N * 1000 for p in pts], [p["err"] / N * 1000 for p in pts], fmt=mk, color=UC[U], ms=5, capsize=2, label=f"U/t = {U}: E/N = {fx(ref / N, 5)}")
            xs = np.array([0, v.max()]); a.plot(xs, (x_["E0"] + x_["slope"] * xs * N - ref) / N * 1000, color=UC[U], lw=1.4)
            a.errorbar([0], [(x_["E0"] - ref) / N * 1000], [(x_["err"] ** 2 + x_["sys"] ** 2) ** .5 / N * 1000], fmt=mk, mfc="white", color=UC[U], ms=7, capsize=3)
        a.plot(DC4[8]["var"] / N, (DC4[8]["E"] - DOP[8]["E"]) / N * 1000, "*", color=UC[8], mec=INK, ms=13, ls="", label="U/t = 8 after C4v stage")
        a.axhline(0, color=INK2, lw=1, ls="--"); a.set_title("Doped: energy vs variance (open marks: extrapolated)"); a.set_xlabel("variance / N")
        a.set_ylabel("energy − plain final state (10⁻³ t per site)"); a.legend(loc="lower right", fontsize=7.5)
        a = axs[3, 1]
        rows_ = [("plain state", DOP[8]["E"] / N, DOP[8]["err"] / N, "o", UC[8]), ("after C4v stage", DC4[8]["E"] / N, DC4[8]["err"] / N, "*", UC[8]), ("CPMC (not a bound)", LIT["cpmc"][0], LIT["cpmc"][1], "D", INK)]
        for y_, (lab, v_, e_, mk, col) in zip((2, 1, 0), rows_):
            a.errorbar(v_, y_, xerr=e_, fmt=mk, color=col, ms=13 if mk == "*" else 8, capsize=3)
            a.annotate(par(v_, e_, 4 if mk == "D" else 6), (v_, y_), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8.5)
        a.set_yticks((2, 1, 0), [r_[0] for r_ in rows_], color=INK); a.set_ylim(-.5, 2.6); a.set_xlim(LIT["cpmc"][0] - .0012, max(DOP[8]["E"] / N, DC4[8]["E"] / N) + .0012)
        a.grid(axis="y", visible=False); a.set_title("Doped, U/t = 8: energy per site"); a.set_xlabel("energy per site (t); lower is to the left"); a.xaxis.set_major_locator(plt.MaxNLocator(5))
        mrow = 4
    else:
        mrow = 3
    heat(axs[mrow, 0], HF[8]["Sq"], 8, "S(q), half filling, U/t = 8"); heat(axs[mrow, 1], HF[8]["Nq"], 8, "N(q), half filling, U/t = 8")
    if mrow == 4:
        heat(axs[5, 0], DOP[8]["Sq"], 8, "S(q), doped, plain state, U/t = 8"); heat(axs[5, 1], DOP[8]["Nq"], 8, "N(q), doped, plain state, U/t = 8")
        heat(axs[6, 0], DC4[8]["Sq"], 8, "S(q), doped, after C4v stage, U/t = 8"); heat(axs[6, 1], DC4[8]["Nq"], 8, "N(q), doped, after C4v stage, U/t = 8")
    else:
        g = axs[4, 0].get_gridspec(); axs[4, 0].remove(); axs[4, 1].remove(); a = fig.add_subplot(g[4, :]); a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for sp_ in a.spines.values(): sp_.set_visible(True); sp_.set_color("#fbb315"); sp_.set_linewidth(1.5)
        a.set_facecolor("#fff6df"); a.text(.5, .5, "Doped (16,16) S(q) and N(q): PENDING, measurement still running", ha="center", va="center", fontsize=11, color=INK)
    fig.suptitle("6×6 Hubbard model with a neural quantum state: results (per-site energies in units of t)", x=.01, ha="left", fontsize=13, fontweight="bold")
    save(fig, PNG, 170)


fig_levels(); fig_stall(); fig_spin(); fig_opt(); fig_fits(); fig_corr(); fig_maps(HF, "maps_hf.png"); fig_c4v(); fig_overview()
if len(LOG["doped"]) >= 30: fig_doped_train()
if DOP: fig_maps(DOP, "maps_doped.png")

# ================================================================ layout helpers
W = A4[0] - 40 * mm
st = lambda n, **k: ParagraphStyle(n, **{**dict(fontName="S", fontSize=10, leading=14.4, textColor=HexColor(INK), spaceAfter=6.5), **k})
body, small = st("b"), st("s", fontSize=8.5, leading=11.6, textColor=HexColor(INK2), spaceAfter=10)
h1 = st("h1", fontName="SB", fontSize=15.5, leading=20, spaceBefore=11, spaceAfter=7, keepWithNext=1)
h2 = st("h2", fontName="SB", fontSize=11.3, leading=15, spaceBefore=6, spaceAfter=4, keepWithNext=1)
cell, cellb = st("c", fontSize=8.6, leading=11.3, spaceAfter=0), st("cb", fontName="SB", fontSize=8.6, leading=11.3, spaceAfter=0)
bul = st("bl", leftIndent=12, bulletIndent=2, spaceAfter=3.5); code = st("cd", fontName="M", fontSize=7.8, leading=11.4, leftIndent=6, backColor=HexColor("#f4f4f3"), borderPadding=6, spaceBefore=6, spaceAfter=12)
S = []
p = lambda t, s=body: S.append(Paragraph(t, s))
H = lambda t, need=55: (S.append(CondPageBreak(need * mm)), p(t, h1))
h = lambda t, need=32: (S.append(CondPageBreak(need * mm)), p(t, h2))
def bl(*t): [S.append(Paragraph(x, bul, bulletText="•")) for x in t]; S.append(Spacer(1, 3))
def tbl(rows, w, num=(), keep=True, pad=3, cap=None):
    assert sum(w) <= 1.001, rows[0]
    t = Table([[Paragraph(str(c), ParagraphStyle("x", parent=(cellb if i == 0 else cell), alignment=2 if j in num else 0)) for j, c in enumerate(r)] for i, r in enumerate(rows)], [x * W for x in w], repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 1, HexColor(INK2)), ("LINEBELOW", (0, 1), (-1, -1), .5, HexColor(GRID)), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), pad), ("BOTTOMPADDING", (0, 0), (-1, -1), pad + 1), ("LEFTPADDING", (0, 0), (0, -1), 0)]))
    g = [t] + ([Spacer(1, 4), Paragraph(cap, small)] if cap else [Spacer(1, 10)])
    S.append(KeepTogether(g)) if keep else S.extend(g)
figno = [0]
def img(f, cap, w=1.0):
    figno[0] += 1; a, b = ImageReader(AS + f).getSize(); S.append(KeepTogether([Image(AS + f, W * w, W * w * b / a), Spacer(1, 3), Paragraph(f"Figure {figno[0]}. {cap}", small)]))
def pend(what):
    t = Table([[Paragraph(f"<b>PENDING: measurement still running.</b> {what} Run make_report_6x6.py again when it has finished; this box is then replaced automatically.", cell)]], [W], hAlign="LEFT")
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1.2, HexColor("#fbb315")), ("BACKGROUND", (0, 0), (-1, -1), HexColor("#fff6df")), ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 9)]))
    S.extend([t, Spacer(1, 10)])

AF = LIT["afqmc"]
cpmc, cpmc_e = LIT["cpmc"]
c4_best = min(("c4v_none", "c4v_M-", "c4v_M+", "c4v_A2", "c4v_B1"), key=lambda r: FIN[r][8]["E"])
n_par, n_par_d = HF[8]["n_params"], FIN["c4v_none"][8]["n_params"]
above_cpmc = lambda e_site: (e_site - cpmc) / abs(cpmc)
e4, s4 = extr_sigma("hubbard_6x6_hf2", 4)
doped_main_rows = len(LOG["doped"])
doped_expected = (CFG["doped"]["adam"] + sum(CFG["doped"]["sr"][:len(CFG["doped"]["stages"])])) if CFG["doped"] else 0

# ================================================================ 1. summary
S.append(Paragraph("A neural network for the 6×6 Hubbard model, on a laptop", st("t", fontName="SB", fontSize=21, leading=27, spaceAfter=4)))
p("The complete account: what was simulated, how it was done, what came out, what went wrong and what is still not shown. It follows the earlier 4×4 report. Computer: an ASUS ProArt P16 with an RTX 4070 Laptop GPU (8 GB). Work started 26 December 2026.", st("sub", fontSize=10.5, leading=14.5, textColor=HexColor(INK2), spaceAfter=12))
p("1. Summary on one page", h2)
p(f"A neural-network wavefunction with {n_par:,} adjustable numbers was trained for 36 sites with periodic edges. At <b>half filling</b> (18 up and 18 down electrons) published quantum Monte Carlo values that are exact within their error bars (<b>AFQMC</b>) exist for comparison. With <b>doping</b> (16 up, 16 down) there is no exact reference.")
rows = [["Case", "Network energy per site (t)", "Reference", "Network minus reference", "Double occ.", "S(π,π)", "Spin S²"]]
for U in U3:
    r = HF[U]; a, ae = AF[U]["E"]; sp = SPIN["hubbard_6x6_hf2"][f"stage{'ABC'[U3.index(U)]}_sr"]
    rows.append([f"half, U/t = {U}", esite(r), par(a / N, ae / N, 5), neg(f"{rel(r, U):+.1e} ({nsig(r, U):.1f} σ)"), fx(r["docc"], 5), fx(r["Sq"][PI21], 3), par(sp["S2"], sp["err"], 3)])
sp = None
rows.append(["half, U/t = 8, best state", esite(POL), par(AF[8]["E"][0] / N, AF[8]["E"][1] / N, 5), neg(f"{rel(POL, 8):+.1e} ({nsig(POL, 8):.1f} σ)"), fx(POL["docc"], 5), fx(POL["Sq"][PI21], 3), par(POL["S2"], POL["S2_err"], 2)])
for U in U3:
    if U in DOP:
        r = DOP[U]; sp = SPIN["doped"].get(f"stage{'ABC'[U3.index(U)]}_sr")
        rows.append([f"doped, U/t = {U}", esite(r), par(cpmc, cpmc_e, 4) + " (CPMC)" if U == 8 else "none", neg(f"{above_cpmc(r['E'] / N):+.1e}") if U == 8 else "–", fx(r["docc"], 5), fx(r["Sq"][PI21], 3), par(sp["S2"], sp["err"], 3) if sp else par(r["S2"], r["S2_err"], 2)])
    else:
        rows.append([f"doped, U/t = {U}", "PENDING", par(cpmc, cpmc_e, 4) + " (CPMC)" if U == 8 else "none", "PENDING", "PENDING", "PENDING", "PENDING"])
if 8 in DC4:
    r = DC4[8]; rows.append(["doped, U/t = 8, after C4v stage", esite(r), par(cpmc, cpmc_e, 4) + " (CPMC)", neg(f"{above_cpmc(r['E'] / N):+.1e}"), fx(r["docc"], 5), fx(r["Sq"][PI21], 3), par(r["S2"], r["S2_err"], 2)])
tbl(rows, (.14, .17, .14, .17, .13, .125, .125), (1, 2, 3, 4, 5, 6),
    cap="Number in parentheses: statistical uncertainty in the last digits. “σ” counts the gap in units of the published AFQMC error bar. “Best state” is a 150-step optimiser test run that ended lower than the main chain. CPMC is approximate and is not a lower or upper limit.")
def gap_words(e_site):
    d = above_cpmc(e_site); return f"{pct(abs(d))} {'above' if d > 0 else 'below'}"
if 8 in DOP:
    if 8 in DC4:
        DOPED_SUMMARY = (f"<b>Doped, U/t = 8:</b> the best energy is {esite(DC4[8], 5)} per site, after a short extra stage with full rotation/mirror averaging ({gap_words(DC4[8]['E'] / N)} CPMC, {par(cpmc, cpmc_e, 4)}; the plain run gave {esite(DOP[8], 5)}). "
                         f"CPMC is approximate and <b>not a bound</b>. The stage cost {train_min('doped_c4v'):.0f} extra minutes, so this is not an equal-time comparison. "
                         f"Stripes: <b>no sign seen on this grid for these states</b> is the verdict of the S(q) and N(q) rule" if all(assess(r)["verdict"].startswith("no sign") for r in (DOP[8], DC4[8])) else
                         f"<b>Doped, U/t = 8:</b> the best energy is {esite(DC4[8], 5)} per site ({gap_words(DC4[8]['E'] / N)} CPMC, which is <b>not a bound</b>; not an equal-time comparison). Stripe check: {assess(DOP[8])['verdict']}")
        DOPED_SUMMARY += "; the grid is too small to settle the question."
    else:
        DOPED_SUMMARY = f"<b>Doped, U/t = 8:</b> the main run gives {esite(DOP[8], 5)} per site, {gap_words(DOP[8]['E'] / N)} CPMC, which is <b>not a bound</b>. The projected stage is still pending. Stripe check: {assess(DOP[8])['verdict']}."
    if any(U not in DOP for U in U3): DOPED_SUMMARY += f" Doped results at U/t = {', '.join(str(U) for U in U3 if U not in DOP)} are still pending."
else:
    DOPED_SUMMARY = f"The main doped run is <b>not finished</b>. The best doped number so far is from a short test run, {esite(FIN[c4_best][8], 5)} per site at U/t = 8, {gap_words(FIN[c4_best][8]['E'] / N)} the CPMC value, which is approximate and not a bound."
p("<b>The honest bottom line.</b>")
bl(f"The energies to quote are the <b>directly measured (variational) ones</b>. At half filling they sit {pct(rel(HF[2], 2), 3)}, {pct(rel(HF[4], 4), 3)} and {pct(rel(HF[8], 8), 2)} above AFQMC. At U/t = 4 and 8 the gap is {nsig(HF[4], 4):.1f} and {nsig(HF[8], 8):.1f} times AFQMC’s own error bar, so the two agree to within about that error bar. This is agreement, <b>not proof of exactness</b>. At U/t = 2 the gap is {nsig(HF[2], 2):.1f} AFQMC error bars.",
   f"The first half-filled run <b>failed in a way the energy barely showed</b>. Its state had the wrong total spin: S(π,π) at U/t = 8 was {HF1[8]['Sq'][PI21]:.2f} instead of {HF[8]['Sq'][PI21]:.2f}, while the energy differed by only {pct(abs(HF1[8]['E'] - HF[8]['E']) / abs(HF[8]['E']), 2)}. A good energy does not guarantee a good state.",
   f"Variance extrapolation did not improve matters. At U/t = 4 it lands {abs(e4) * 1000:.2f}×10<super>−3</super> t per site <b>below</b> AFQMC ({abs(s4):.1f} σ): it overshoots.",
   DOPED_SUMMARY,
   "Every run used one random seed. Two ways of reaching the U/t = 8 state differ by more than their error bars. No superconductivity or stripe claim is made, and no record is claimed.")
img("levels.png", "The single-electron levels of the 6×6 lattice without repulsion. The violet shell is only partly filled, which is the source of several difficulties below (section 4).", .80)

# ================================================================ 2. model
H("2. The model and the question")
p("The <b>Hubbard model</b> is one of the simplest descriptions of electrons in a solid that keeps their mutual repulsion. Electrons live on a square grid of <b>sites</b>. Each has a <b>spin</b>, up or down. Two things compete:")
bl("<b>Hopping (t).</b> Electrons lower their energy by moving to a neighbouring site. All energies here are in units of t.",
   "<b>Repulsion (U).</b> Two electrons on the same site cost energy U. Two electrons of equal spin can never share a site.")
p("The grid is 6 by 6 with <b>periodic</b> edges in both directions (the left edge touches the right, the top touches the bottom). Two fillings were studied. <b>Half filling</b>: 36 electrons on 36 sites. <b>Doped</b>: 32 electrons, a filling of 32/36 = 0.889, so about one hole in nine sites. Repulsion strengths U/t = 2, 4 and 8 run from weak to strong.")
p("The question is the <b>ground state</b>: the lowest-energy quantum state, its energy and its properties. The quantities measured are:")
tbl([["Symbol", "Plain meaning"], ["E/N, Var/N", "Energy per site; spread of the sampled energies per site (zero for an exact eigenstate)"],
     ["D", "Share of sites holding two electrons (double occupancy)"], ["K", "Kinetic (hopping) part of the total energy"],
     ["C(r)", "Spin correlation: average of S<sub>z</sub>(0)·S<sub>z</sub>(r), with S<sub>z</sub> = (n<sub>up</sub> − n<sub>dn</sub>)/2"],
     ["S(q), S(π,π)", "Fourier transform of C(r); at q = (π,π) it measures the chessboard (antiferromagnetic) spin pattern"],
     ["N(q)", "The same for charge (electron number). A sharp peak would signal a charge pattern such as stripes"],
     ["S²", "Total spin of the whole state. The exact ground state here has 0"]], (.18, .82))
h("2.1 Why this is beyond exact diagonalisation", 30)
from math import comb
dim18, dim16 = comb(36, 18) ** 2, comb(36, 16) ** 2
dim44 = comb(16, 8) ** 2
p(f"<b>Exact diagonalisation</b> writes down one number for every arrangement of electrons and solves for the lowest state. On the 4×4 grid that is {dim44:,} arrangements, which the earlier report solved on this laptop. On 6×6 it is {sci(dim18)} arrangements at (18,18) and {sci(dim16)} at (16,16). Storing one 8-byte number per arrangement at (18,18) would take about {dim18 * 8 / 1e18:,.0f} exabytes, before any calculation. So the answer cannot be checked against an exact solution computed here. It can only be compared with other methods, and only at half filling is one of them exact within error bars.")
p("A <b>neural quantum state</b> replaces the huge table by a formula: a neural network that returns the number for any arrangement it is given. The <b>variational principle</b> says the average energy of any such wavefunction cannot lie below the true ground-state energy. So lower is better, up to the random sampling error.")

# ================================================================ 3. machine
H("3. Machine and software", 60)
tbl([["Item", "Used"], ["Computer", "ASUS ProArt P16 laptop"], ["GPU (did the training and measuring)", "NVIDIA RTX 4070 Laptop, 8 GB; memory limited to 80%"],
     ["System", "Windows 11; Linux (Ubuntu) under WSL2, about 15 GB of memory visible to Linux"],
     ["Software (pinned versions)", f"JAX {LOCK.get('jax', '?')}, NetKet {LOCK.get('netket', '?')}, Flax {LOCK.get('flax', '?')}, Optax {LOCK.get('optax', '?')}, NumPy {LOCK.get('numpy', '?')}"],
     ["Numbers", "32-bit network weights; network evaluations in chunks of 512"],
     ["Recovery", "A checkpoint every 50 steps; on running out of memory the code halves chunk size, then sample count, and resumes. No out-of-memory event occurred in the finished runs"]], (.32, .68))
p("The environment is the same one as in the 4×4 work. Some checks ran beside training, so individual timings include that competition.")
h("3.1 Live viewers", 40)
p(f"One small program (viewer_6x6.py) serves two browser pages on this computer only. <b>http://localhost:8765</b> shows charts of the training (viewer_6x6.html). <b>http://localhost:8765/3d</b> shows a 3D scene (viewer_3d.html, plain WebGL2): the lattice as a sheet or as a torus, with its spin pattern. The program reads the training log and the saved snapshots, and draws electrons from its own small sampler on the CPU, so it takes no graphics memory from training. Training step time did not change with it open ({NOTES['viewer_step_s']:.1f} s per step before and after). It is started with: wsl -d Ubuntu -- bash ./w.sh python viewer_6x6.py")

# ================================================================ 4. shell analysis
H("4. Shell analysis: what the starting state has to be")
p(f"Without repulsion each electron occupies a wave with a definite energy. The levels are shown in figure 1. A filling is a <b>closed shell</b> if every level is either completely full or completely empty; then the U = 0 ground state is unique. The closed fillings per spin on 6×6 are {', '.join(str(int(x)) for x in np.cumsum([l[1] for l in SHELL['levels']])[:5])} and so on.")
p(f"<b>The starting premise in the brief was wrong.</b> It assumed (18,18) is a closed shell. It is not. 18 electrons per spin is 13 in the full levels plus {SHELL['hf']['shell_electrons']} in {SHELL['levels'][4][1]} orbitals of zero energy. (16,16) is 13 plus {SHELL['doped']['shell_electrons']} in the same {SHELL['levels'][4][1]}. Both fillings are <b>open shells</b>: a very large number of states share the same energy at U = 0 ({SHELL['hf']['n_degenerate']:,} at (18,18), {SHELL['doped']['n_degenerate']:,} at (16,16)).")
p("A tiny repulsion picks the right combination. This can be computed exactly on a CPU (degenerate perturbation theory, shell_analysis_6x6.py). The first version of that script used the Lanczos method, which missed exact copies of degenerate states and produced nonsense such as non-integer spins. It was replaced by a full diagonalisation with each state labelled by total spin, momentum and rotation/mirror symmetry (the group <b>C4v</b>; its patterns are named A1, A2, B1, B2 and E).")
tbl([["", "(18,18), half filling", "(16,16), doped"],
     ["Electrons in the open shell", f"{SHELL['hf']['shell_electrons']} + {SHELL['hf']['shell_electrons']}", f"{SHELL['doped']['shell_electrons']} + {SHELL['doped']['shell_electrons']}"],
     ["First-order energy of the best states (× U)", f"{SHELL['hf']['E1']:.4f}", f"{SHELL['doped']['E1']:.4f}"],
     ["The same without any correlation (× U)", f"{SHELL['hf']['E1_uncorrelated']:.4f}", f"{SHELL['doped']['E1_uncorrelated']:.4f}"],
     ["States tied at first order", f"{SHELL['hf']['n_ground']} (one for each total spin 0 to 5)", f"{SHELL['doped']['n_ground']}, of which {SHELL['doped']['content'][0]['n']} have total spin 0"],
     ["Unique reference state?", "Yes: one total-spin-0 state, momentum (0,0), symmetry B1", "No: several symmetry and momentum sectors stay tied"]], (.36, .32, .32))
h("4.1 Building a pure spin-0 start", 45)
p("The simple starting state puts up electrons on one half of the chessboard and down electrons on the other, inside the open shell. It has the right first-order energy but mixes total spins:")
tbl([["Total spin S", "0", "1", "2", "3", "4", "5"], ["Weight in the chessboard start"] + [fx(x, 4) for x in C2W],
     ["After one rotation angle (4×4 recipe) and spin swap"] + [fx(ONE_ANGLE[i], 3) for i in range(6)],
     ["After two angles and spin swap (used)"] + [fx(TWO_ANGLE[i], 3) for i in range(6)]], (.4,) + (.1,) * 6, range(1, 7))
p(f"Rotating all spins by an angle β multiplies the weight of spin S by a known curve (a Legendre polynomial of cos β). Swapping up and down removes the odd S. In the 4×4 work one angle then removed the rest. On 6×6 one angle leaves {pct(ONE_ANGLE[4], 1)} of spin 4. Two determinants at cos β = 0 and √(3/5), with weights 4/9 and 5/9, remove everything except spin 0. At (16,16) the shell holds only spins up to 3, so one angle is enough.")

# ================================================================ 5. wavefunction
H("5. The wavefunction, its symmetries and its cost")
p("For one arrangement of electrons the model returns one number. It is built from:")
bl(f"<b>A convolutional network.</b> A small filter applied at every site of the periodic grid ({CFG['hubbard_6x6_hf2']['features']} channels, {CFG['hubbard_6x6_hf2']['blocks']} residual blocks of 3×3 filters).",
   f"<b>Backflow orbitals in {CFG['hubbard_6x6_hf2']['n_det']} determinants.</b> A <b>determinant</b> of a square table (one row per electron) gives the sign change required when two electrons are exchanged. <b>Backflow</b> means the table entries depend on where all other electrons are, through the network. The table is 36×36 at half filling.",
   "<b>A Jastrow factor.</b> A positive correction from the network plus a direct charge-charge and spin-spin term between every pair of sites.",
   "<b>Symmetry averaging</b> over 72 operations: 36 shifts of the grid times swapping up and down.")
h("5.1 How it differs from the literal design, and why", 45)
p("The direct way to average over 72 operations is to evaluate the determinants once per operation: 36 shifts × 2 spin swaps × 2 determinants = <b>144 determinants of size 36×36</b> for every arrangement. That version was built and timed (called “free” orbitals).")
p("The version used gives each orbital a definite momentum (a <b>Bloch wave</b> exp(ik·r) multiplied by coefficients that the network corrects). A shift of the grid then only multiplies each determinant by a constant, or turns it into its spin-swapped partner. The sum over 72 operations collapses to <b>4 determinants</b>, evaluated exactly rather than term by term.")
p("This is not the same family of functions as the literal design: the orbitals are restricted to this momentum form, and the total momentum is fixed by the chosen orbitals. It has fewer parameters. The trade was made for speed, and the two were not compared in accuracy.")
BN = {(b["orbitals"], b["features"], b["pg"]): b for b in BENCH}
rows = [["Variant", "Parameters", "Seconds per training step", "Peak GPU memory", "Used?"]]
for k, lab, used in ((("free", 32, "none"), "Literal design: 144 determinants", "No"), (("bloch", 32, "none"), "Momentum orbitals: 4 determinants", "Yes"),
                     (("bloch", 48, "none"), "Same with 48 channels", "No"), (("bloch", 32, "B1"), "Same plus full C4v averaging (×8)", "Short stage only")):
    b = BN[k]; rows.append([lab, f"{b['params']:,}", f"{b['t_step']:.1f}", f"{b['vram']:.2f} GiB", used])
tbl(rows, (.38, .13, .2, .15, .14), (1, 2, 3), cap="Single timing tests at half filling (bench_6x6.jsonl). Training timings in section 15 differ somewhat because of other load.")
p(f"Network parameters: {n_par:,} at half filling and {n_par_d:,} doped. A second saving: the code lists only the electron hops that are really possible, {BN[('bloch', 32, 'none')]['hops']:.0f} per arrangement on average, instead of the library’s fixed-size list of {NOTES['netket_hops']}.")
p("Rotations and mirrors of the grid (C4v) are <b>not</b> averaged by default. Full averaging multiplies the cost by about 8. A cheaper variant averaging one mirror only (×2) was added for the doped test (section 11).")
from xml.sax.saxutils import escape
TLOG = open(ARG.testlog, encoding="utf-8", errors="replace").read() if os.path.exists(ARG.testlog) else ""
PREC = J("runs/precision_check.json")
TWHAT = "The code has its own test script (test_model_6x6.py: U = 0 energy, zero total spin of the start, shift and spin-swap invariance, agreement of the local energy with NetKet’s operator, gradients)."
TSAVED = "The other checks that are saved are the 4×4 validation (section 7) and the symmetry values of the final states (section 10)."
TLINES = [x.strip() for x in TLOG.splitlines() if x.strip().startswith(("ok ", "random parameters"))]
if "Traceback" in TLOG or "AssertionError" in TLOG:
    err = next((x.strip() for x in reversed(TLOG.splitlines()) if "Error" in x), "see the log")
    p(f"{TWHAT} <b>Its logged run FAILED</b> (runs/test_model_6x6.log): checks printed before it stopped: {len(TLINES)}. The error was: {escape(err[:300])}. The cause has to be understood before the model code is relied on. {TSAVED}")
elif "ALL PASS" in TLOG:
    p(f"{TWHAT} It was run again and <b>all its checks passed</b>. It printed (runs/test_model_6x6.log):")
    bl(*[escape(x[3:] if x.startswith("ok ") else x) for x in TLINES])
    ld = re.search(r"slogdet, max error ([0-9.e+-]+)", TLOG)
    if ld: p(f"The last line is the largest error of a 36×36 log-determinant in 32-bit arithmetic on random test matrices, {ld.group(1)}. There the test only requires the signs to agree; it sets no limit on this error" + (". The effect on real states was measured separately, below." if PREC else ", and its effect on the results was not measured."))
    p(TSAVED)
else:
    p(f"{TWHAT} Its printed output was not saved to a file, so no numbers from it are quoted here. The measured checks that are saved are the 4×4 validation (section 7) and the symmetry values of the final states (section 10).")

if PREC:
    h("5.2 Does 32-bit arithmetic matter?", 90)
    p("The same trained state and the same electron arrangements were used to compute the local energy twice, once in 32-bit and once in 64-bit arithmetic (precision_check.py). All values are per site.")
    NAMES = {"runs/hubbard_6x6_hf2": "half filling, corrected", "runs/p6_both": "half filling, best state", "runs/hubbard_6x6_doped": "doped, plain", "runs/hubbard_6x6_doped_c4v": "doped, C4v stage"}
    rows = [["State", "32-bit minus 64-bit (mean)", "Typical single arrangement (rms)", "Largest single", "Error of the reported energy", "Mean ÷ that error"]]
    CMP = []
    for r_ in PREC.values():
        ev = J(f"{r_['run']}/eval.json"); U_ = f"{r_['U']:g}"; se = ev["final"][U_]["err"] / N
        lab = f"{NAMES.get(r_['run'], r_['run'])}, U/t = {U_}"; CMP.append((lab, r_["mean_diff"], r_["mean_diff_err"], se, r_["n"]))
        rows.append([lab, sci(r_["mean_diff"]) + " ± " + sci(r_["mean_diff_err"]), sci(r_["rms_diff"]), sci(r_["max_abs"]), sci(se), f"{abs(r_['mean_diff']) / se:.2f}"])
    grp = sorted(((n_, [c[0] for c in CMP if c[4] == n_]) for n_ in {c[4] for c in CMP}), key=lambda g: len(g[1]))
    used = "; ".join(f"{n_:,} for " + (f"the other {len(l)} states" if len(grp) > 1 and k == len(grp) - 1 else (f"all {len(l)} states" if len(grp) == 1 else " and ".join(f"“{x}”" for x in l))) for k, (n_, l) in enumerate(grp))
    tbl(rows, (.24, .23, .15, .11, .15, .12), (1, 2, 3, 4, 5), cap="Arrangements used (precision_check.json): " + used + ".")
    worst = max((abs(c[1]) + 2 * c[2]) / c[3] for c in CMP); meanr = max(abs(c[1]) / c[3] for c in CMP)
    over = [c for c in CMP if abs(c[1]) >= c[3]]
    unsure = [c for c in CMP if abs(c[1]) < c[3] and abs(c[1]) + 2 * c[2] >= c[3]]
    if not over and not unsure:
        p(f"In every state tested the average shift is smaller than the statistical error of the reported energy (at most {meanr:.2f} times it, and still only {worst:.2f} times after adding twice the uncertainty of the shift). In plain words: at the precision quoted, using 32-bit numbers for the local energy does not change these energies. This does not test its effect on training or on which arrangements get sampled.")
    elif not over:
        p(f"The average shift is below the statistical error of the reported energy in every state (at most {worst:.2f} times it), but for {', '.join(c[0] for c in unsure)} its own uncertainty is too large to be sure of that. This does not test the effect on training or on which arrangements get sampled.")
    else:
        p(f"For {', '.join(c[0] for c in over)} the average shift is <b>not smaller</b> than the statistical error of the reported energy (up to {worst:.2f} times it). In plain words: there the last digits of the quoted energy depend on the arithmetic used. This does not test the effect on training or on which arrangements get sampled.")
    if "runs/hubbard_6x6_doped_c4v/stageC_sr" not in PREC: p("The state after the C4v stage is not in the file yet, so these statements do not cover it.")

# ================================================================ 6. sampling etc
H("6. Sampling, learning and measuring")
c = CFG["hubbard_6x6_hf2"]
h("6.1 Sampling", 30)
p(f"Arrangements are drawn with the <b>Metropolis</b> method: {c['n_chains']} independent <b>walkers</b> (chains) propose small changes and accept or reject them so that each arrangement appears as often as the wavefunction says. Each training step uses {c['n_samples']:,} samples, with {c['sweep']} proposed changes between kept samples. Proposals are single hops; from U/t = 4 on, a share of {c['p_swap']:.1f} instead swaps the contents of two neighbouring sites. Numbers of up and down electrons are fixed. <b>Acceptance</b> is the share of proposals taken; <b>R-hat</b> near 1 means the walkers agree.")
h("6.2 Local energy, learning and the optimiser", 45)
p("For each sampled arrangement a <b>local energy</b> is computed (repulsion on the site, plus the hopping terms weighted by ratios of the wavefunction). Its average estimates the energy, its spread is the <b>variance</b>. The network is changed to lower the energy.")
bl(f"<b>AdamW</b>, a general-purpose optimiser, for the first 300 steps at U/t = 2 in runs started from nothing (100 in the short trials).",
   "<b>MinSR</b> (stochastic reconfiguration): it accounts for how each weight actually changes the wavefunction. A small number called <b>damping</b> (diag_shift) stabilises it. The step size (learning rate, lr) rises briefly to its peak and then decays smoothly to a twentieth of it. Large updates are clipped.",
   "<b>Warm start.</b> U/t = 2 first, then 4, then 8, each starting from the previous weights.",
   "<b>Spin penalty</b> (added after the first run failed): train on H + 0.1·S². S² is exactly zero for a spin-0 state, so the true ground state is unchanged, but states mixed with higher spin now cost energy. All reported energies are of H alone.")
p("The optimiser never sees the reference energies; they are only printed.")
h("6.3 How the reported numbers are measured", 45)
p(f"After training the network is frozen. Fresh walkers with a new random seed (1,024 of them) produce {HF[8]['n']:,} samples for each final state (65,536 for the doped C4v comparison). Errors come from the scatter between walkers. Each saved snapshot of the training is measured with 65,536 samples.")
p("<b>Variance extrapolation.</b> Better states have smaller variance. A straight line through (variance, energy) points of one U is extended to zero variance. The points are weighted by their errors; the error bar is enlarged if the line fits badly (measured by χ²/dof, about 1 when the line fits), and the spread of the result when one point is left out at a time is reported as a second, systematic uncertainty.")
p("Variance is reported per site (Var/N). The other common normalisation Var/N² is 36 times smaller.")

# ================================================================ 7. validation
H("7. Validation on 4×4")
v44 = FIN["val_4x4_bloch"]
p(f"Before 6×6, the new momentum-orbital model was run on 4×4, where exact energies are known from the earlier work: {sum(1 for _ in LOG['val_4x4_bloch']):,} training steps in total ({CFG['val_4x4_bloch']['adam']} AdamW and {sum(CFG['val_4x4_bloch']['sr'])} MinSR), {train_min('val_4x4_bloch'):.1f} minutes.")
rows = [["U/t", "Network, per site", "Exact, per site", "Relative error", "Earlier 4×4 design", "Extrapolated", "Extrap. − exact"]]
for U, L_ in zip(U3, "ABC"):
    r = v44[U]; ex = ED[str(U)]["E"]; x = EXTR["val_4x4_bloch"][U]
    rows.append([U, par(r["E"] / 16, r["err"] / 16, 6), fx(ex / 16, 6), sci((r["E"] - ex) / abs(ex)), sci(OLD44[L_]["rel"]), par(x["E0"] / 16, x["err"] / 16, 6), neg(f"{(x['E0'] - ex) / 16:+.6f}")])
tbl(rows, (.06, .17, .14, .14, .15, .17, .14), (1, 2, 3, 4, 5, 6), cap="“Earlier 4×4 design” is the relative error of the final run in the 4×4 report (precise.json), which used a different network and training schedule.")
p("All three variational energies lie above the exact values, as they must. The accuracy is good but does not reach that of the earlier, separately tuned 4×4 run. <b>The extrapolation already overshoots here</b>: it ends below the exact energy at all three U. The same is seen again on 6×6 at U/t = 4.")

# ================================================================ 8. first run
H("8. Half filling, first run: what failed")
c1 = CFG["hubbard_6x6_hf"]
p(f"The first production run used {c1['adam']} AdamW steps, then {c1['sr'][0]}, {c1['sr'][1]} and {c1['sr'][2]:,} MinSR steps at U/t = 2, 4, 8, with peak step size {c1['lr_sr']} and damping {c1['diag_shift']:g}. It took {train_min('hubbard_6x6_hf'):.1f} minutes, peaked at {vram('hubbard_6x6_hf'):.2f} GiB and had no memory failure. The training energy stopped improving early in each stage and then drifted up, although the variance did not get worse.")
rows = [["U/t", "Best 100-step window", "Its energy per site", "Last 100 steps", "Drift upward"]]
for U, stg in zip(U3, "ABC"):
    q = sr_rows("hubbard_6x6_hf", stg); w = [(np.mean([x["e"] for x in q[i:i + 100]]), i) for i in range(0, len(q) - 99, 100)]; best, i = min(w); last = w[-1][0]
    rows.append([U, f"steps {i} to {i + 99}", fx(best, 5), fx(last, 5), sci(last - best)])
tbl(rows, (.08, .25, .23, .2, .2), (2, 3, 4), cap="MinSR steps of each stage, averaged in blocks of 100 (runs/hubbard_6x6_hf/log.jsonl).")
img("stall.png", "Training energy relative to AFQMC, 50-step averages. Solid: first run, which flattens and at U/t = 4 and 8 creeps upward. Dashed, darker: the corrected run of section 10 (which starts from the first run’s U/t = 2 state). Vertical scales differ between panels.")
rows = [["U/t", "Measured energy per site", "Relative to AFQMC", "Var/N", "S(π,π)", "S² (512 configurations)"]]
for U in U3:
    r = HF1[U]; rows.append([U, esite(r), neg(f"{rel(r, U):+.1e} ({nsig(r, U):.1f} σ)"), fx(r["var"] / N, 5), fx(r["Sq"][PI21], 3), par(r["S2"], r["S2_err"], 2)])
tbl(rows, (.07, .23, .2, .13, .1, .25), (1, 2, 3, 4, 5), cap="Final frozen measurements of the first run. All eight rotation/mirror operations gave the B1 values expected from section 4 to within a few tenths of a percent.")
p("Taken alone, the energies look respectable. The warning sign is the last column: <b>the total spin is not zero</b>. The starting state is an exact spin-0 state, but nothing forces the trained network to stay one.")

# ================================================================ 9. diagnosis
H("9. Diagnosing it, including a wrong turn", 120)
h("9.1 The drift follows the spin contamination", 70)
p("Every saved snapshot was re-examined for total spin and S(π,π) with 4,096 configurations (spin_check.py).")
for U, stg in ((4, "B"), (8, "C")):
    rows = [[f"U/t = {U}: snapshot", "Energy per site", "Var/N", "S²", "S(π,π) (4,096)"]]
    E1 = {**EV["hubbard_6x6_hf"]["snaps"], **{r["name"]: r for r in HF1.values()}}
    for k, v in sorted([(k, v) for k, v in SPIN["hubbard_6x6_hf"].items() if v["U"] == U], key=lambda kv: (kv[0].startswith("stage"), kv[0])):
        rows.append([f"MinSR step {int(k.split('_')[-1])}" if k.startswith("snap") else "final state", esite(E1[k]), fx(E1[k]["var"] / N, 5), par(v["S2"], v["err"], 2), par(v["Spipi"], v["Spipi_err"], 3)])
    tbl(rows, (.24, .24, .16, .16, .2), (1, 2, 3, 4))
p("Later training mostly lowered the variance while the energy stopped improving or rose, the spin grew, and S(π,π) stayed low or fell. So energy was not a straight line in variance. A fit shows that adding the spin as a second variable explains the points at U/t = 4 and 8 (at U/t = 2, variance alone already fits):")
rows = [["U/t", "χ²/dof, variance only", "χ²/dof, variance and S²", "Two-variable intercept per site", "AFQMC per site"]]
ALL1 = {**EV["hubbard_6x6_hf"]["snaps"], **{r["name"]: r for r in HF1.values()}}
for U in U3:
    ks = [k for k, v in SPIN["hubbard_6x6_hf"].items() if v["U"] == U]
    y = np.array([ALL1[k]["E"] for k in ks]); e = np.array([ALL1[k]["err"] for k in ks]); var = np.array([ALL1[k]["var"] for k in ks]); s2 = np.array([SPIN["hubbard_6x6_hf"][k]["S2"] for k in ks]); out = []
    for cols in ((var,), (var, s2)):
        A = np.stack([np.ones(len(ks)), *cols], 1); cf = np.linalg.lstsq(A / e[:, None], y / e, rcond=None)[0]; out.append((float((((y - A @ cf) / e) ** 2).sum() / (len(ks) - A.shape[1])), cf[0]))
    rows.append([U, f"{out[0][0]:.1f}", f"{out[1][0]:.1f}", fx(out[1][1] / N, 5), fx(AF[U]["E"][0] / N, 5)])
tbl(rows, (.08, .2, .24, .28, .2), (1, 2, 3, 4), cap="Five or six points and two or three fitted numbers. This is evidence about the cause, not an energy estimate: the two-variable intercepts at U/t = 4 and 8 fall below AFQMC.")
h("9.2 Five optimiser tests", 75)
p("All five start from the first run’s final U/t = 8 state and run 150 MinSR steps with peak lr 0.03 (the main run’s peak was 0.1). Each variant changes one thing relative to the control, except the last, which changes two.")
rows = [["Test", "Change", "Energy per site (last 40 steps)", "Minus control (10<super>−4</super>)", "Var/N", "S²", "Time"]]
for r, lab, ch in OPT:
    o = OP[r]; d, de = vs_ctl(r)
    rows.append([lab, ch, par(o["E"], o["err"], 6), "–" if r == "p6_control" else neg(f"{d * 1e4:+.2f}({round(de * 1e4 * 100)})"),
                 fx(o["var"], 5), par(o["S2"], o["S2e"], 2) if o["S2e"] else fx(o["S2"], 2) + "*", f"{train_min(r):.0f} min"])
tbl(rows, (.14, .23, .18, .15, .11, .11, .08), (2, 3, 4, 5, 6), cap="Training averages, one seed each. * = mean of the noisier estimates made during training; others are separate 4,096-configuration checks. For the start state S² = " + par(SPIN["hubbard_6x6_hf"]["stageC_sr"]["S2"], SPIN["hubbard_6x6_hf"]["stageC_sr"]["err"], 2) + ".")
img("opt.png", "The five optimiser tests. Left: energy (lower is better). Right: remaining total spin (zero is correct). All points are at U/t = 8.")
last100 = np.mean([x["e"] for x in sr_rows("hubbard_6x6_hf", "C")[-100:]])
p(f"<b>Smaller step size alone</b> already removed much of the drift: the control ended at {fx(OP['p6_control']['E'], 6)} against {fx(last100, 6)} for the last 100 steps of the first run.")
d_big, de_big = vs_ctl("p6_big"); d_sh, de_sh = vs_ctl("p6_shift")
p(f"<b>The wrong turn.</b> After the damping test, the first explanation written down was that MinSR was fitting sampling noise. If so, more samples should help. They did not: with four times the samples the energy was {abs(d_big) * 1e4:.2f}×10<super>−4</super> <b>worse</b> than the control and S² stayed at {OP['p6_big']['S2']:.2f}. <b>The sampling-noise explanation is not supported and was withdrawn.</b>")
p(f"What helped was stronger damping ({abs(d_sh) * 1e4:.2f}×10<super>−4</super> lower) and the spin penalty. A plausible reason for the damping effect is that with weak damping the update is dominated by directions the variational metric barely constrains. <b>This was not tested.</b>")
p(f"Removing the contamination by the penalty lowered the energy, which confirms the cause by intervention (one seed). Damping plus penalty was the best of the five and was adopted. Picking the best of five on noisy averages is optimistic; the fresh-sample measurement of the next section is what counts.")

# ================================================================ 10. corrected run
H("10. Half filling, corrected run: the results")
c2 = CFG["hubbard_6x6_hf2"]
p(f"A full new chain was run, starting from the first run’s final U/t = 2 state: {c2['sr'][0]}, {c2['sr'][1]} and {c2['sr'][2]} MinSR steps at U/t = 2, 4, 8, peak lr {c2['lr_sr']}, damping {c2['diag_shift']:g}, spin penalty {c2['spin_pen']:g}, a new seed. It took {train_min('hubbard_6x6_hf2'):.1f} minutes, {sum(c2['sr']):,} steps, peak {vram('hubbard_6x6_hf2'):.2f} GiB, no memory failure. A full chain, not just a final polish, was needed to get spin-clean snapshots over a wide range of variance.")
q = sr_rows("hubbard_6x6_hf2", "C"); wins = [np.mean([x["e"] for x in q[i:i + 100]]) for i in range(0, len(q) - 99, 100)]
p(f"At U/t = 8 the training energy, in blocks of 100 steps, ends {', '.join(fx(w, 6) for w in wins[-4:])}: flat, with no upward drift.")
h("10.1 Energies", 40)
rows = [["U/t", "E/N, variational", "AFQMC E/N", "Relative gap", "Gap / AFQMC error", "Var/N", "Var/N²"]]
for U in U3:
    r = HF[U]; a, ae = AF[U]["E"]
    rows.append([U, esite(r), par(a / N, ae / N, 5), neg(f"{rel(r, U):+.1e}"), neg(f"{nsig(r, U):.1f}"), fx(r["var"] / N, 5), fx(r["var"] / N ** 2, 6)])
rows.append(["8 (best)", esite(POL), par(AF[8]["E"][0] / N, AF[8]["E"][1] / N, 5), neg(f"{rel(POL, 8):+.1e}"), neg(f"{nsig(POL, 8):.1f}"), fx(POL["var"] / N, 5), fx(POL["var"] / N ** 2, 6)])
tbl(rows, (.09, .18, .16, .14, .15, .14, .14), (1, 2, 3, 4, 5, 6), cap="AFQMC relative error bars are " + ", ".join(sci(AF[U]["E"][1] / abs(AF[U]["E"][0])) for U in U3) + " at U/t = 2, 4, 8. R-hat of all final measurements is at most " + f"{max(HF[U]['rhat'] for U in U3):.4f}; acceptance " + ", ".join(f"{HF[U]['acc']:.2f}" for U in U3) + ".")
diff = (POL["E"] - HF[8]["E"]) / N; dsig = abs(diff) / ((POL["err"] ** 2 + HF[8]["err"] ** 2) ** .5 / N)
p(f"The “best” row is the 150-step damping-plus-penalty test of section 9. It is {sci(abs(diff))} per site lower than the full chain, {dsig:.0f} times their combined statistical error. The two training paths end in slightly different states, so the <b>uncertainty from the optimisation path (about 2×10<super>−4</super> at U/t = 8) is larger than the statistical error bars</b>.")
h("10.2 Other observables", 50)
rows = [["U/t", "D, network", "D, AFQMC", "K (total), network", "K, AFQMC as printed", "AFQMC E − P", "S² (4,096)"]]
for U, stg in zip(U3, "ABC"):
    r = HF[U]; A_ = AF[U]; sp = SPIN["hubbard_6x6_hf2"][f"stage{stg}_sr"]
    rows.append([U, par(r["docc"], r["docc_err"], 5), par(A_["P"][0] / (U * N), A_["P"][1] / (U * N), 5), par(r["kin"], r["kin_err"], 3), par(*A_["K"], 3),
                 par(A_["E"][0] - A_["P"][0], (A_["E"][1] ** 2 + A_["P"][1] ** 2) ** .5, 3), par(sp["S2"], sp["err"], 4)])
tbl(rows, (.06, .16, .16, .16, .16, .15, .15), (1, 2, 3, 4, 5, 6), cap="AFQMC D is derived from the printed potential energy P as P/(36U). K + P should equal E.")
dz = [(HF[U]["docc"] - AF[U]["P"][0] / (U * N)) / ((HF[U]["docc_err"] ** 2 + (AF[U]["P"][1] / (U * N)) ** 2) ** .5) for U in U3]
kz = [(HF[U]["kin"] - AF[U]["K"][0]) / (HF[U]["kin_err"] ** 2 + AF[U]["K"][1] ** 2) ** .5 for U in U3]
ep4 = AF[4]["E"][0] - AF[4]["P"][0]; gap4 = AF[4]["K"][0] - ep4
kz4b = (HF[4]["kin"] - ep4) / (HF[4]["kin_err"] ** 2 + AF[4]["E"][1] ** 2 + AF[4]["P"][1] ** 2) ** .5
p(f"Double occupancy agrees within {max(abs(z) for z in dz):.1f} combined error bars. Kinetic energy agrees at U/t = 2 and 8.")
p(f"<b>A mismatch at U/t = 4, and what it probably is.</b> The network’s K is {abs(kz[1]):.1f} combined error bars below the printed AFQMC K. However, the printed row does not add up: E − P = {fx(ep4, 3)} but K is printed as {fx(AF[4]['K'][0], 3)}, a difference of {abs(gap4):.3f}. The other two U values add up within their errors. Against E − P the network’s K differs by {abs(kz4b):.1f} error bars. The network’s energy and double occupancy agree with the printed E and P, which suggests that the printed K is the misprint. That is an inference, not something confirmed with the authors. Note also that the total energy is only second order sensitive to errors in the wavefunction, while K and D are first order, so real differences in K with agreeing E are possible.")
h("10.3 Spin correlations", 70)
ks, _ = corr_by_distance(HF[2]["spin_corr"])
rows = [["U/t", "S(π,π)", "N(π,π)", "C(r), r = (0,0)", "C(r), nearest neighbour", "C(r), farthest (3,3)", "First-run S(π,π)"]]
for U in U3:
    r = HF[U]; kk, y = corr_by_distance(r["spin_corr"], False)
    rows.append([U, par(r["Sq"][PI21], r["Sq_err"][PI21], 4), par(r["Nq"][PI21], r["Nq_err"][PI21], 4), fx(y[0], 4), fx(y[1], 4), fx(y[-1], 4), par(HF1[U]["Sq"][PI21], HF1[U]["Sq_err"][PI21], 4)])
tbl(rows, (.07, .15, .15, .15, .17, .16, .15), (1, 2, 3, 4, 5, 6))
img("corr.png", "Spin correlation multiplied by the chessboard sign, averaged over equivalent separations. Positive values at all distances mean an antiferromagnetic pattern; it strengthens with U/t.", .94)
img("maps_hf.png", "Spin structure factor S(q) (top) and charge structure factor N(q) (bottom) of the corrected run over all 36 momenta. Each panel has its own colour scale, from zero. The spin signal concentrates at (π,π); the charge signal has no sharp spike at a nonzero momentum that would indicate a charge pattern.")
p("<b>No published value of S(π,π) for this cluster at zero temperature was found</b> in two extended searches, so these values are not compared with anything. Note that S(π,π) here uses the z component of spin only.")
h("10.4 Spin content before and after", 75)
img("spin.png", "Total spin (top, correct value 0) and S(π,π) (bottom) at the saved snapshots. Circles and solid: first run. Open squares and dashed: corrected run. Each snapshot uses 4,096 configurations.")
p(f"The contamination had cut S(π,π) at U/t = 8 from {HF[8]['Sq'][PI21]:.2f} to {HF1[8]['Sq'][PI21]:.2f}, while the energy moved by only {pct(abs(HF1[8]['E'] - HF[8]['E']) / abs(HF[8]['E']), 2)}. The two runs also differ in optimiser settings, so the whole difference cannot be assigned to spin alone.")
h("10.5 Extrapolation", 60)
rows = [["U/t", "Run", "Extrapolated E/N", "Statistical; leave-one-out", "χ²/dof", "Minus AFQMC", "σ"]]
for U in U3:
    for run, lab in (("hubbard_6x6_hf", "first"), ("hubbard_6x6_hf2", "corrected")):
        x = EXTR[run][U]; d, z = extr_sigma(run, U)
        rows.append([U, lab, fx(x["E0"] / N, 6), f"{x['err'] / N:.6f}; {x['sys'] / N:.6f}", f"{x['chi2_dof']:.1f}", neg(f"{d:+.6f}"), neg(f"{z:+.1f}")])
tbl(rows, (.06, .13, .18, .24, .1, .17, .08), (2, 3, 4, 5, 6), cap="σ divides the difference by the combined statistical, leave-one-out and AFQMC errors.")
img("fits.png", "Energy against variance per site with the fitted line. Black diamond: value at zero variance. Grey band: AFQMC and its error.")
p(f"Spin-clean snapshots bring χ²/dof at U/t = 4 and 8 from {EXTR['hubbard_6x6_hf'][4]['chi2_dof']:.0f} and {EXTR['hubbard_6x6_hf'][8]['chi2_dof']:.0f} to about {EXTR['hubbard_6x6_hf2'][4]['chi2_dof']:.0f}. The line still <b>overshoots at U/t = 4 ({abs(s4):.1f} σ below AFQMC)</b>, the same direction as on 4×4. So the extrapolated values are <b>not</b> better than the variational ones, and the variational ones are the headline. At U/t = 2 and 8 the extrapolation is consistent with AFQMC.")
h("10.6 Comparison with other neural-network results", 55)
rows = [["U/t", "Zhou et al. (K=1), relative error", "This work, relative error", "Huang et al., E/N", "This work, E/N"]]
for U in U3:
    rows.append([U, sci(LIT["zhou"][U]), sci(rel(HF[U], U)) + (f" (best {sci(rel(POL, 8))})" if U == 8 else ""), fx(LIT["huang"], 4) + " (no error bar)" if U == 8 else "–", fx(HF[U]["E"] / N, 5) + (f" (best {fx(POL['E'] / N, 5)})" if U == 8 else "")])
tbl(rows, (.07, .22, .26, .2, .25), (1, 2, 3, 4))
p("Both published works are on the same 6×6 periodic cluster at half filling. Our energies are slightly lower than these printed values. <b>This is not a record claim</b>: the comparison ignores compute budgets, other papers may exist, and a lower value reported for a larger variant in one of these papers was seen only in a page summary and is unverified, so it is not used. A further paper on 6×6 at U/t = 8 uses open edges and is not comparable.")

# ================================================================ 11. doping
H("11. Doping: (16,16), two holes of each spin")
p(f"Removing four electrons is the regime where competing orders (stripes, pairing) are debated. There is no exact reference. The one value for the same cluster is <b>CPMC</b> (constrained-path Monte Carlo), {par(cpmc, cpmc_e, 4)} per site at U/t = 8. It relies on an approximation and is <b>not a bound</b>, so a variational energy may lie above or below the truth relative to it.")
tbl([["Method (thermodynamic limit, filling 0.875, U/t = 8)", "Energy per site"]] + [[a, b] for a, b in LIT["tdl"]], (.62, .2), (1,),
    cap="LeBlanc et al. 2015. Infinite lattice and a different filling: background only, not the same system as ours.")
h("11.1 Starting point", 30)
p(f"Section 4 showed that no unique U → 0 state exists at (16,16): {SHELL['doped']['n_ground']} states tie, {SHELL['doped']['content'][0]['n']} of them with spin 0, spread over several momenta and symmetries. A choice had to be made: a spin-0 rotation of the chessboard start with one angle. Three versions of how the second determinant fills the shell were trained from scratch with the same budget ({CFG['d6_one']['adam']} AdamW, then {', '.join(map(str, CFG['d6_one']['sr']))} MinSR steps).")
h("11.2 Three trials", 55)
rows = [["Trial", "Second determinant", "E/N at U/t = 8 (last 50 steps)", "S²", "S(π,π)", "Time"]]
for r, lab, _ in TRIAL:
    t = TR[r]; rows.append([r, lab, par(t["E"], t["err"], 6), par(t["spin"]["S2"], t["spin"]["err"], 3), fx(t["spin"]["Spipi"], 3), f"{train_min(r):.0f} min"])
tbl(rows, (.11, .31, .24, .14, .1, .1), (2, 3, 4, 5), cap="Energy errors come from five blocks of ten training steps. S² and S(π,π): 4,096 configurations.")
es = [TR[r]["E"] for r, *_ in TRIAL]; me = max(TR[r]["err"] for r, *_ in TRIAL)
p(f"The three are tied: the spread is {sci(max(es) - min(es))} per site against statistical errors of about {sci(me)}. Their spin is far cleaner than in the failed half-filled run. All end about {pct(above_cpmc(np.mean(es)), 1)} above the CPMC value.")
h("11.3 What symmetry the doped state has", 75)
p("Each trained state was split into its rotation/mirror components (c4v_check.py, 8,192 configurations). The weights of all components add to 1.")
rows = [["Trial", "U/t", "A1", "A2", "B1", "B2", "E"]]
for r, *_ in TRIAL:
    for U, stg in zip(U3, "ABC"):
        w = TR[r]["c4v"][stg]["weight"]; rows.append([r, U] + [fx(w[k][0], 3) for k in ("A1", "A2", "B1", "B2", "E")])
tbl(rows, (.16, .08, .12, .12, .12, .12, .12), range(1, 7), pad=2)
p("All three starting fillings reach the same mixture at every U: about half <b>A2</b> and half <b>B1</b>. So the unprojected doped state <b>breaks the fourfold rotation</b>: it is unchanged by a half turn and odd under the diagonal mirrors, while the state and its quarter-turned copy have zero overlap within error (they are orthogonal), which is what an equal mix of A2 and B1 means. The starting filling did not matter.")
p("The energies of the two halves were then computed separately without retraining (irrep_energy.py, 65,536 samples):")
rows = [["Trial", "E(B1) − E(A2), total energy at U/t = 8", "Per site"]]
spl = []
for r, *_ in TRIAL:
    a_, b_ = TR[r]["irr"]["C"]["split"]; spl.append(a_); rows.append([r, par(a_, b_, 3), par(a_ / N, b_ / N, 5)])
tbl(rows, (.2, .45, .25), (1, 2))
wt = np.array([TR[r]["irr"]["C"]["split"][1] ** -2.0 for r, *_ in TRIAL]); wm, we = float((wt * spl).sum() / wt.sum()), float(wt.sum() ** -.5)
p(f"The splitting is not resolved: the error-weighted mean of the three is {neg(f'{wm:+.3f}')} ± {we:.3f} in total energy, so the test resolves about {we / N:.4f} per site. No gain from projecting an already trained state was resolved at that precision." +
  (f" The gain of the later C4v stage (section 11.6), {abs(DC4[8]['E'] - DOP[8]['E']) / N:.4f} per site, is no larger than that." if 8 in DC4 and 8 in DOP and abs(DC4[8]['E'] - DOP[8]['E']) / N <= we / N else ""))
h("11.4 The C4v test: equal wall time", 80)
p(f"Five versions continued from the same trial state (d6_one, U/t = 8), each for about 20 minutes: no projection, one mirror even or odd, and full projection onto A2 or B1. The one-mirror option is enough in principle because the other symmetries are already present: in a test on 48 arrangements the two mirror halves added to the original within {NOTES['mirror_sum']} and correlated {NOTES['mirror_corr'][0]} and {NOTES['mirror_corr'][1]} with the full B1 and A2 projections.")
rows = [["Variant", "Steps", "s/step", "Peak GiB", "E/N (65,536 fresh samples)", "Var/N", "S²", "Measure time"]]
for r, lab, _ in C4V:
    f_ = FIN[r][8]; rows.append([lab, len(LOG[r]), f"{med_dt(r):.2f}", f"{vram(r):.2f}", esite(f_), par(f_["var"] / N, f_["var_err"] / N, 5), par(f_["S2"], f_["S2_err"], 2), f"{f_['sec']:,.0f} s"])
tbl(rows, (.08, .08, .08, .08, .23, .19, .12, .12), (1, 2, 3, 4, 5, 6, 7))
img("c4v.png", "Result of the equal-time test. Left: energy, where all five overlap within about two error bars. Right: variance, lower for the full projections.")
(a2, a2e), (b1, b1e) = vs_plain("c4v_A2"), vs_plain("c4v_B1"); (va, vae), (vb, vbe) = vs_plain("c4v_A2", "var", "var_err"), vs_plain("c4v_B1", "var", "var_err")
p(f"<b>In energy it is a tie.</b> Full projection is {abs(a2) * 1e4:.1f}×10<super>−4</super> (A2, error {a2e * 1e4:.1f}×10<super>−4</super>) and {abs(b1) * 1e4:.1f}×10<super>−4</super> (B1, error {b1e * 1e4:.1f}×10<super>−4</super>) lower than no projection: not significant. <b>Variance is lower</b>, by {abs(va):.4f} ± {vae:.4f} (A2) and {abs(vb):.4f} ± {vbe:.4f} (B1) per site. It reaches this with {len(LOG['c4v_A2'])} steps against {len(LOG['c4v_none'])}. The mirror shortcut gives no gain. The expectation written down beforehand was that full projection would lose; it did not. The price: measuring a fully projected state costs {FIN['c4v_A2'][8]['sec'] / FIN['c4v_none'][8]['sec']:.1f} times more.")

# ---- main doped run
h("11.5 The main doped run", 70)
cd = CFG["doped"] or {}
if cd:
    p(f"Trained from nothing without projection: {cd.get('adam', 0)} AdamW steps, then MinSR {', '.join(map(str, cd['sr'][:len(cd['stages'])]))} at U/t = {', '.join(f'{u:g}' for u in cd['Us'])}, peak lr {cd['lr_sr']}, damping {cd['diag_shift']:g}, spin penalty {cd.get('spin_pen', 0):g}, seed {cd['seed']}. These settings follow the lessons of section 9 (the peak lr of 0.1 had drifted).")
if doped_main_rows and doped_main_rows < doped_expected:
    last = LOG["doped"][-1]
    p(f"When this document was built, the training log held {doped_main_rows:,} of {doped_expected:,} steps (now at U/t = {last['U']:g}).")
elif doped_main_rows:
    p(f"Training: {doped_main_rows:,} steps, {train_min('doped'):.1f} minutes (sum of step times), peak {vram('doped'):.2f} GiB.")
if len(LOG["doped"]) >= 30:
    img("doped_train.png", "Training history of the main doped run, 10-step averages (energy) and medians (variance per site). These are noisy training estimates, not the final measurements.")
missU = [U for U in U3 if U not in DOP]
if missU: pend(f"Frozen measurement of the main doped run at U/t = {', '.join(map(str, missU))}: energy, variance, double occupancy, S(π,π), N(q) and extrapolation.")
if DOP:
    rows = [["U/t", "E/N, variational", "Var/N", "D", "K (total)", "S(π,π)", "S²", "Extrapolated E/N (χ²/dof)"]]
    for U, stg in zip(U3, "ABC"):
        if U not in DOP: continue
        r = DOP[U]; sp = SPIN["doped"].get(f"stage{stg}_sr"); x = EXTR["doped"].get(U)
        rows.append([U, esite(r), fx(r["var"] / N, 5), par(r["docc"], r["docc_err"], 5), par(r["kin"], r["kin_err"], 3), par(r["Sq"][PI21], r["Sq_err"][PI21], 3),
                     par(sp["S2"], sp["err"], 3) if sp else par(r["S2"], r["S2_err"], 2) + "*", f"{fx(x['E0'] / N, 5)} ({x['chi2_dof']:.1f})" if x else "–"])
    tbl(rows, (.06, .17, .1, .14, .13, .12, .12, .16), (1, 2, 3, 4, 5, 6, 7), cap=("* = 512-configuration estimate because the separate spin check is not available. " if any(f"stage{'ABC'[U3.index(U)]}_sr" not in SPIN["doped"] for U in DOP) else "S²: 4,096 configurations. ") + "Plain state, without projection. No extrapolated doped value is used as a headline.")
    if 8 in DOP:
        d_ = DOP[8]["E"] / N - cpmc
        p(f"At U/t = 8 the plain state is {abs(d_):.4f} per site ({pct(abs(d_) / abs(cpmc))}) {'above' if d_ > 0 else 'below'} the CPMC value. CPMC is approximate and not a bound, so this gap is not an error of either method by itself." +
          (f" The final state of this campaign, after the C4v stage of section 11.6, is lower: {esite(DC4[8], 6)}, {gap_words(DC4[8]['E'] / N)} CPMC. It is the best doped U/t = 8 energy." if 8 in DC4 else ""))
        q = sr_rows("doped", "C")
        if len(q) >= 300:
            w6 = [float(np.mean([x["e"] for x in q[i:i + 50]])) for i in range(len(q) - 300, len(q), 50)]; creep = w6[0] - w6[-1]
            p(f"<b>Not fully converged.</b> The last six 50-step windows of the U/t = 8 training average {', '.join(fx(w, 6) for w in w6)} per site. " +
              (f"The energy was still creeping down, by {sci(creep)} over the last 250 steps, unlike the flat half-filled stage of section 10. More steps would probably lower it a little. At that rate the creep does not explain the distance from CPMC ({abs(d_):.4f})." if creep > 1e-4 else "No clear downward trend remains."))
        vr = DOP[8]["var"] / HF[8]["var"]
        p(f"<b>The doped state is described less well.</b> Its variance per site at U/t = 8 is {DOP[8]['var'] / N:.4f}, {vr:.1f} times that of the half-filled chain ({HF[8]['var'] / N:.4f}) and {DOP[8]['var'] / POL['var']:.1f} times that of the best half-filled state ({POL['var'] / N:.4f}).")
    if EXTR["doped"]:
        h("Doped variance extrapolation", 45)
        rows = [["U/t", "Extrapolated E/N", "Statistical", "Leave-one-out spread", "χ²/dof", "Points"]]
        for U in U3:
            x = EXTR["doped"].get(U)
            if x: rows.append([U, fx(x["E0"] / N, 6), f"{x['err'] / N:.6f}", f"{x['sys'] / N:.6f}", f"{x['chi2_dof']:.1f}", x["n_points"]])
        tbl(rows, (.08, .2, .16, .22, .12, .1), (1, 2, 3, 4, 5), cap="Per site. eval.json stores these for the whole lattice; they are divided by 36 here.")
        L8 = doped_loo()
        if L8:
            x = EXTR["doped"][8]; d8 = x["E0"] / N - cpmc; z8 = abs(d8) / (((x["err"] / N) ** 2 + (x["sys"] / N) ** 2 + cpmc_e ** 2) ** .5)
            p(f"At U/t = 8 one point ({L8[0]}) controls the line: without it the result is {fx(L8[1], 4)}, with it {fx(L8[2], 4)}. The extrapolated value is {abs(d8):.4f} {'below' if d8 < 0 else 'above'} CPMC, {z8:.1f} combined errors: compatible, but too loose to be useful. The half-filled U/t = 4 line and the 4×4 test overshot, so these numbers are rough and <b>none of them is used as a result</b>.")
if 8 in DOP:
    c4 = float(np.mean([q[0] for q in DOP[8]["pg"]["C4"]])); sd = float(np.mean([q[0] for q in DOP[8]["pg"]["sd"]]))
    p(f"Symmetry of the measured U/t = 8 state: overlap with its quarter-turned copy {neg(f'{c4:+.3f}')}, with its diagonal mirror image {neg(f'{sd:+.3f}')} (±1 means fully symmetric, 0 means orthogonal). " +
      ("It breaks the fourfold rotation, like the trial states." if abs(c4) < .2 else ("It keeps the fourfold symmetry, unlike the trial states." if abs(c4) > .8 else "It is only partly symmetric under the quarter turn.")))
h("11.6 The short C4v stage", 45)
cc = CFG["doped_c4v"] or {}
p(f"After the main run, {cc['sr'][0] if cc else 50} MinSR steps with full B1 projection {'were' if 8 in DC4 else 'are to be'} added from its U/t = 8 state (seed {cc['seed'] if cc else 32}). B1 was chosen because it tied with A2 and had the lowest nominal energy.")
if 8 in DC4:
    rows = [["State at U/t = 8", "E/N", "Var/N", "D", "S(π,π)", "S²"]]
    for lab, r in (("main run, no projection", DOP.get(8)), ("after C4v stage (B1)", DC4[8])):
        if r: rows.append([lab, esite(r), fx(r["var"] / N, 5), par(r["docc"], r["docc_err"], 5), par(r["Sq"][PI21], r["Sq_err"][PI21], 3), par(r["S2"], r["S2_err"], 2)])
        else: rows.append([lab] + ["PENDING"] * 5)
    tbl(rows, (.28, .2, .12, .16, .13, .11), (1, 2, 3, 4, 5), cap="S² here is the 512-configuration estimate made with the measurement.")
    if 8 in DOP:
        d_ = (DC4[8]["E"] - DOP[8]["E"]) / N; e_ = (DC4[8]["err"] ** 2 + DOP[8]["err"] ** 2) ** .5 / N
        p(f"Energy change from the stage: {neg(f'{d_ * 1e4:+.1f}')} ± {e_ * 1e4:.1f} in units of 10<super>−4</super> per site, {abs(d_) / e_:.1f} statistical errors. Variance per site changes from {DOP[8]['var'] / N:.5f} to {DC4[8]['var'] / N:.5f}.")
        p(f"<b>This is the best doped U/t = 8 energy</b>: {esite(DC4[8], 6)} per site, {gap_words(DC4[8]['E'] / N)} CPMC. It is <b>not an equal-time comparison</b>: the stage cost {train_min('doped_c4v'):.0f} more minutes of training, at {med_dt('doped_c4v'):.0f} s per step against {med_u8('doped'):.1f} s at U/t = 8 in the main run. The equal-time test of section 11.4 was a tie. So the final state gained; that projection is the better use of time is not shown.")
        el = [x["e"] for x in LOG["doped_c4v"]]; pl_ = [x["e"] for x in LOG["doped"] if x["stage"] == "C"][-50:]
        if len(el) >= 50:
            hv = lambda v: par(float(np.mean(v)), float(np.std(v, ddof=1) / len(v) ** .5), 6)
            p(f"The training average was already lower in the first 25 steps of the stage ({hv(el[:25])}) than at the end of the plain run (last 50 steps: {hv(pl_)}), and it did not improve in the last 25 ({hv(el[-25:])}). So how much of the gain is the projection itself and how much is the extra training is not separated. (Training averages; errors ignore step-to-step correlation.)")
else:
    n_ = len(LOG["doped_c4v"])
    pend(f"Frozen measurement of the doped C4v stage ({'training log holds ' + str(n_) + ' steps' if n_ else 'its training had not written a log yet'}).")

# ---- stripe check
h("11.7 Stripe and charge-order check from N(q) and S(q)", 70)
p("A <b>stripe</b> state would show a charge pattern as a peak in N(q) at a momentum such as (±π/3, 0) or (±2π/3, 0), or the same along y, together with the spin peak moving off (π,π) to a neighbouring momentum. The 6×6 grid offers only these few momenta, so this is a coarse test.")
if DOP:
    img("maps_doped.png", "Doped (16,16): S(q) (top) and N(q) (bottom) for the measured U/t values. Each panel has its own colour scale, from zero.", 1.0 if len(DOP) == 3 else .55)
    STATES = [(f"plain, U/t = {U}", DOP[U]) for U in U3 if U in DOP] + ([("C4v stage, U/t = 8", DC4[8])] if 8 in DC4 else [])
    rows = [["State", "Largest S(q)", "Largest N(q)", "Local maxima of N(q), largest first", "N at (π/3,0) / (0,π/3)", "N at (2π/3,0) / (0,2π/3)"]]
    for lab, r in STATES:
        s_ = np.array(r["Sq"]); n_ = np.array(r["Nq"]); i, j = divmod(int(s_.argmax()), 6); k, l = divmod(int(n_.argmax()), 6); seen = set(); lm = []
        for v, a_, b_, z_, q_ in assess(r)["peaks"]:
            if (a_, b_) not in seen: lm.append(f"{qname(a_, b_)} {v:.3f}"); seen |= orbit(a_, b_)
        rows.append([lab, f"{s_.max():.3f} at {qname(i, j)}", f"{n_.max():.3f} at {qname(k, l)}", "; ".join(lm[:3]) or "none", f"{n_[6]:.3f} / {n_[1]:.3f}", f"{n_[12]:.3f} / {n_[2]:.3f}"])
    tbl(rows, (.16, .16, .16, .22, .15, .15), (4, 5))
    p(f"How the verdict is reached: a spin peak counts as moved if some momentum beats (π, π) by more than two combined errors. A charge maximum counts if it beats every neighbour that is not its mirror image by more than two combined errors; it is called sharp if it is more than {SHARP:g} times the average of its four nearest momenta. These thresholds were chosen for this report.")
    VD = {}
    for lab, r in STATES: VD.setdefault(assess(r)["verdict"], []).append(lab)
    for v_, labs in VD.items():
        head = labs[0] if len(labs) == 1 else (f"All {len(labs)} states ({'; '.join(labs)})" if len(labs) == len(STATES) else "; ".join(labs))
        p(f"<b>{head}:</b> {v_}.")
    p("These statements are about this grid and these states only. A 6×6 periodic lattice allows wave vectors in steps of π/3, so a stripe of period 8 does not fit on it, and a variational state with this variance can miss a competing order.")
    h("Do the two diagonals agree?", 80)
    sd = float(np.mean([q[0] for q in DOP[8]["pg"]["sd"]])) if 8 in DOP else None
    p("A state that keeps the symmetry of the square gives the same S(q) and N(q) at (q, q) and at (q, −q). " +
      (f"Comparing the x with the y direction, as an earlier version of this check did, tests nothing: the plain state is odd under the diagonal mirror (character {neg(f'{sd:.3f}')}), so x and y must nearly agree whatever the state does along the diagonals. " if sd is not None else "") +
      "The table therefore compares the two diagonals, over the four independent pairs.")
    if 2 in DOP:
        a2_, e2_ = np.array(DOP[2]["Sq"]).reshape(6, 6), np.array(DOP[2]["Sq_err"]).reshape(6, 6)
        xy_ = [(float(abs(a2_[i, j] - a2_[j, i]) / min(a2_[i, j], a2_[j, i])), float(abs(a2_[i, j] - a2_[j, i]) / np.hypot(e2_[i, j], e2_[j, i]))) for i in range(6) for j in range(i + 1, 6) if min(a2_[i, j], a2_[j, i]) > 1e-9]
        top_d = max(diag_test(DOP[2], "Sq")["rel"], 1e-9)
        p(f"That agreement is not exact: at U/t = 2 the plain state’s S(q) still differs between x and y by up to {pct(max(x_[0] for x_ in xy_), 1)} ({max(x_[1] for x_ in xy_):.1f} errors), because the mirror symmetry is learned, not imposed, so it is only nearly exact. This is tiny next to the diagonal difference ({pct(top_d, 0)} at the same U).")
    rows = [["State", "Quantity", "Largest pair", "Value at (q, q′)", "Value at mirrored", "Difference", "Errors"]]
    for lab, r in STATES:
        for key, nm in (("Sq", "S(q), spin"), ("Nq", "N(q), charge")):
            t = diag_test(r, key); z, i, j, k, u, v, rl = t["top"]
            rows.append([lab, nm, f"{qname(i, j)} and {qname(i, k)}", f"{u:.4f}", f"{v:.4f}", pct(rl, 1), f"{z:.1f}"])
    tbl(rows, (.16, .13, .25, .12, .12, .13, .09), (3, 4, 5, 6), pad=2, cap="“Difference” is relative to the smaller of the two. “Errors” is the difference in combined statistical errors.")
    pl = [diag_test(DOP[U], "Sq")["rel"] for U in U3 if U in DOP]
    txt_ = f"In the plain state the largest diagonal difference in S(q) is {pct(min(pl), 0)} to {pct(max(pl), 0)}, depending on U. "
    if 8 in DC4:
        ts, tn = diag_test(DC4[8], "Sq"), diag_test(DC4[8], "Nq")
        txt_ += (f"In the C4v state the difference is gone: over the four pairs, p = {ts['p']:.2f} for spin and {tn['p']:.2f} for charge. " if min(ts["p"], tn["p"]) > .05 else f"The C4v state gives p = {ts['p']:.3f} for spin and {tn['p']:.3f} for charge over the four pairs. ")
    p(txt_ + "Picking the largest of several pairs gives about 2 errors by chance, so differences of that size mean nothing.")
    if 8 in DC4:
        lower = DC4[8]["E"] < DOP[8]["E"]
        p("<b>What the diagonal difference means.</b> The plain state is a superposition of two sectors, A2 and B1, whose energies cannot be told apart within our errors (section 11.3). Mixing them makes the two diagonals differ. It is <b>not evidence of stripes, nor of a nematic phase</b> (a state that spontaneously prefers one direction): the C4v state has no such difference by construction" + (" and has the lower energy." if lower else "."))
        xs_, xn_ = xy_test(DC4[8], "Sq"), xy_test(DC4[8], "Nq")
        p(f"<b>A check on the error bars.</b> In the C4v state any x-versus-y difference must be noise. For S(q), {xs_['n']} independent pairs give χ² = {xs_['chi2']:.1f} (p = {xs_['p']:.3f}, largest {xs_['top']:.1f} errors); for N(q), χ² = {xn_['chi2']:.1f} (p = {xn_['p']:.2f}). So the S(q) error bars may be up to about {err_factor():.1f} times too small. One low p-value among many tests can also be chance. No conclusion here depends on it.")
    if missU: pend(f"Structure factors at U/t = {', '.join(map(str, missU))}.")
else:
    pend("Stripe and charge-order check of the main doped run (needs N(q) and S(q) from its eval.json).")
    p(f"Early hint only, from the short test run with the lowest energy (U/t = 8): {assess(FIN[c4_best][8])['verdict']}. Short runs are not the final word.")

# ================================================================ 12. problems
H("12. Everything that went wrong, and what was done")
tbl([["Problem", "What happened", "What was done"],
 ["Closed-shell assumption", "The brief took (18,18) as closed; it is open.", "Shell analysis; a spin-0 start built for the open shell."],
 ["First shell analysis", "Lanczos missed exact degenerate copies (non-integer spins, lopsided momentum lists).", "Replaced by dense diagonalisation with symmetry labels."],
 ["4×4 spin recipe", f"One rotation angle leaves {pct(ONE_ANGLE[4], 1)} spin 4 on 6×6.", "Two determinants at two angles: exact spin 0."],
 ["Literal design too slow", f"{BN[('free', 32, 'none')]['t_step']:.1f} s per step with 144 determinants.", "Momentum orbitals, 4 determinants."],
 ["First run stalled and drifted", "Energy rose late in training; extrapolation unusable.", "Diagnosed (section 9); new chain."],
 ["Spin contamination", f"S² up to {max(v['S2'] for v in SPIN['hubbard_6x6_hf'].values()):.2f}; S(π,π) biased low.", "Spin penalty 0.1 S²; more damping."],
 ["Wrong explanation", "Drift blamed on sampling noise.", "Disproved by the 4× samples test; withdrawn."],
 ["Step size too large late on", "Peak lr 0.1 was too aggressive.", "Peak lr 0.05 in the new runs (0.03 in tests)."],
 ["Wrong prediction", "Full C4v projection was expected to lose at equal time.", "It tied in energy with lower variance; reported as found."],
 ["Extrapolation overshoots", f"U/t = 4 ends {abs(s4):.1f} σ below AFQMC; also seen on 4×4.", "Variational energies used as headline."],
 ["Published table", "At U/t = 4 the printed AFQMC K, P and E do not add up.", "Both comparisons shown (section 10.2)."],
 ["Empty symmetry check", "An x-versus-y comparison of S(q) and N(q) was used to look for broken fourfold symmetry. It could not fail: the doped state is nearly symmetric under x↔y because of its mirror symmetry.", "Replaced by the comparison of the two diagonals (section 11.7)."],
 ["Small slips", "A helper script hung waiting for input; a kill command matched its own shell; Windows has no Python, so a viewer patch had to run in Linux.", "Fixed by hand; no effect on results."]], (.2, .45, .35), keep=False)

# ================================================================ 13. deviations
H("13. Deviations from the brief", 70)
tbl([["Brief or first plan", "What was actually done", "Reason"],
 ["(18,18) is a closed shell", "Treated as an open shell with a constructed spin-0 start", "The premise is false (section 4)"],
 ["Projection by an explicit sum, 144 determinants", "Analytic projection with momentum orbitals, 4 determinants; a more restricted orbital family", "Cost (section 5)"],
 ["Peak step size 0.1", "0.05 in the corrected and doped runs", "0.1 drifted"],
 ["Default damping 1e-3", "1e-2", "Lower energy in tests"],
 ["Energy only as the training target", "H + 0.1 S²; reported energies are of H", "Spin contamination"],
 ["One training chain at half filling", "Two chains; both reported", "The first failed"],
 ["C4v symmetry", (f"Not projected during the training chains. A {len(LOG['doped_c4v'])}-step B1 stage was added at the end of the doped run at U/t = 8; it gives the best doped energy there. Half filling: not projected" if 8 in DC4 else "Not projected in the headline runs; a short B1 stage at the end of the doped run (not yet measured)"), f"Cost (about {med_u8('doped_c4v') / med_u8('doped'):.1f} times per step); the equal-time test was a tie" if 8 in DC4 else "Cost, and no resolved energy gain"]], (.3, .42, .28), keep=False)
p("This list covers the deviations recorded in the lab notes and visible in the run settings.")

# ================================================================ 14. limitations
H("14. Limitations: what is not shown", 70)
if any(U not in DOP for U in U3) or 8 not in DC4: bl("<b>This build is incomplete.</b> Some doped measurements were still running; the boxes in section 11 show which.")
bl("<b>Not exact.</b> Variational energies are upper limits up to sampling error. Agreement with AFQMC at U/t = 4 and 8 is at the level of about one AFQMC error bar, which is large compared with ours.",
   "<b>One seed per run.</b> Run-to-run scatter is unknown. Optimiser-path differences of about 2×10<super>−4</super> at U/t = 8 already exceed the statistical errors.",
   "<b>No exact doped reference.</b> CPMC is approximate and not a bound. Thermodynamic-limit numbers describe a different system.",
   "<b>One lattice size, one set of edges.</b> No finite-size scaling; nothing is claimed about the infinite lattice.",
   "<b>No superconducting correlations were measured.</b> No claim about superconductivity is made.",
   "<b>The doped symmetry is only partly settled.</b> Without projection the state mixes A2 and B1 and breaks the fourfold rotation. The pure B1 state was trained for a short stage at U/t = 8 only; an A2 state was not trained that far, U/t = 2 and 4 were not projected, and which sector is lower is not resolved.",
   "<b>The doped run is not fully converged</b> at U/t = 8, and its variance is several times that at half filling.",
   "<b>Stripe order is not excluded.</b> No sign was seen on this grid for these states; a period-8 stripe does not fit on 6×6.",
   f"<b>S(q) error bars</b> may be up to about {err_factor():.1f} times too small (section 11.7).",
   "<b>S(π,π) has no outside check.</b> No published zero-temperature value for this cluster was found.",
   "<b>The extrapolation is unreliable</b> and no extrapolated energy is presented as a result.",
   "<b>Why stronger damping helps is untested.</b> The best optimiser variant was chosen among five on noisy training averages.",
   "<b>No claim of novelty or record.</b> The method family is established; the value here is a documented, checked run on a laptop.",
   "<b>Cost of the two designs.</b> The momentum-orbital model was not compared in accuracy with the literal one.")

if 8 in DOP and 8 in DC4:
    h("14.1 Conclusion", 60)
    bl(f"At half filling the network reaches {fx(HF[2]['E'] / N, 5)}, {fx(HF[4]['E'] / N, 5)} and {fx(HF[8]['E'] / N, 5)} per site at U/t = 2, 4, 8, above AFQMC by {pct(rel(HF[2], 2), 3)}, {pct(rel(HF[4], 4), 3)} and {pct(rel(HF[8], 8), 2)}.",
       f"Doped, the plain run reaches {', '.join(fx(DOP[U]['E'] / N, 5) for U in U3 if U in DOP)} at U/t = 2, 4, 8. The best U/t = 8 state, after the C4v stage, is {fx(DC4[8]['E'] / N, 5)}, {gap_words(DC4[8]['E'] / N)} CPMC. There is no exact doped reference.",
       "The doped state is described less well than the half-filled one. No stripe sign is seen on this grid for these states, and nothing is claimed about superconductivity or records.")

# ================================================================ 15. runtime, files, reproduction
H("15. Runtime, memory, files and how to reproduce", 150)
names = [("val_4x4_bloch", "4×4 validation"), ("hubbard_6x6_hf", "half filling, first run"), ("p6_control", "test: control"), ("p6_shift", "test: damping"), ("p6_big", "test: samples"), ("p6_spin", "test: penalty"),
         ("p6_both", "test: both"), ("d6_one", "doped trial one"), ("d6_plus", "doped trial plus"), ("d6_minus", "doped trial minus")] + [(r, f"C4v test {l}") for r, l, _ in C4V] + [("hubbard_6x6_hf2", "half filling, corrected"), ("doped", "doped main run"), ("doped_c4v", "doped C4v stage")]
rows = [["Run", "Steps", "Training min", "Median s/step", "Peak GiB", "Measurement min"]]
tot_t = tot_m = peak = 0
for r, lab in names:
    meas = sum(v.get("sec", 0) for k in ("final", "snaps") for v in ((EV[r] or {}).get(k, {})).values()) / 60
    if not LOG[r]: rows.append([lab, "not started", "–", "–", "–", "–"]); continue
    running = r in ("doped", "doped_c4v") and len(LOG[r]) < (CFG[r]["adam"] + sum(CFG[r]["sr"][:len(CFG[r]["stages"])]))
    tot_t += train_min(r); tot_m += meas; peak = max(peak, vram(r))
    rows.append([lab + (" (running)" if running else ""), f"{len(LOG[r]):,}", f"{train_min(r):.1f}", f"{med_dt(r):.2f}", f"{vram(r):.2f}", f"{meas:.0f}" if meas else ("pending" if r.startswith("doped") else "–")])
tbl(rows, (.34, .1, .15, .14, .11, .16), (1, 2, 3, 4, 5), pad=2,
    cap=f"Sum of training step times in this table: {tot_t / 60:.1f} hours; recorded measurement time: {tot_m / 60:.1f} hours. Spin checks, symmetry analyses, shell analysis and timing tests are extra. Other load affected some step times. Peak GiB is per process.")
if 8 in DC4:
    p(f"Doped campaign alone: training {train_min('doped'):.1f} minutes plus {train_min('doped_c4v'):.1f} minutes for the C4v stage, peak GPU memory {vram('doped'):.2f} and {vram('doped_c4v'):.2f} GiB. Largest peak of any run in the table: {peak:.2f} GiB.")
import time as _t
def when(path): return _t.strftime("%d Dec, %H:%M", _t.localtime(os.path.getmtime(path))) if os.path.exists(path) else "–"
h("15.1 Timeline", 80)
tbl([["Finished", "Step"], [when("shell_6x6.json"), "Shell analysis"], [when("bench_6x6.jsonl"), "Timing tests"], [when("runs/val_4x4_bloch/log.jsonl"), "4×4 validation"],
     [when("runs/hubbard_6x6_hf/log.jsonl"), "First half-filled run (the failure)"], [when("runs/d6_minus/log.jsonl"), "Three doped trials"], [when("runs/p6_both/log.jsonl"), "Five optimiser tests"],
     [when("runs/c4v_B1/log.jsonl"), "Equal-time C4v test (training)"], [when("runs/hubbard_6x6_hf2/log.jsonl"), "Corrected half-filled run (training)"], [when(f"{ARG.doped}/log.jsonl"), "Main doped run (training)"],
     [when(f"{ARG.doped_c4v}/log.jsonl"), "Doped C4v stage (training)"], [when(f"{ARG.doped_c4v}/eval.json"), "Last frozen measurement"]], (.22, .6), pad=1.5,
    cap="Local times, taken from the time each file was last written. Work started on 26 December at about 12:34 (lab notes).")
h("15.2 Files", 70)
tbl([["File or folder", "Contents"], ["model_6x6.py", "Network, momentum orbitals, symmetry, local energy, total spin, sampling moves"],
     ["train_6x6.py", "Curriculum training, snapshots, checkpoints, memory recovery"], ["eval_6x6.py", "Frozen measurements and extrapolation (eval.json)"],
     ["spin_check.py, spin_vs_energy.py", "Total spin of snapshots (spin.json) and the fits of section 9"], ["c4v_check.py, irrep_energy.py", "Symmetry weights and energies of the halves"],
     ["shell_analysis_6x6.py, shell_6x6.json", "Open-shell analysis"], ["bench_6x6.py, bench_6x6.jsonl", "Timing and memory of model variants"],
     ["test_model_6x6.py, test_mirror.py, test_spin2.py", "Correctness tests"], ["queue1.sh to queue6.sh", "The exact job sequences that produced the runs"],
     ["cmp_opt.py, cmp_c4v.py, stage_means.py", "Comparison summaries"], ["precision_check.py", "32-bit against 64-bit local energies (precision_check.json)"], ["viewer_6x6.py", "Server for the live browser views (section 3.1)"], ["viewer_6x6.html, viewer_3d.html", "Live chart page and live 3D page"],
     ["runs/", "One folder per run: config.json, log.jsonl, checkpoints, eval.json, spin.json"], ["notes_6x6.md", "Running lab notes"],
     ["make_report_6x6.py, report_6x6_assets/", "This document, hubbard_6x6_results.png and the figures"]], (.4, .6), keep=False, pad=1.2)
h("15.3 How to reproduce", 75)
p("From the project folder in Windows PowerShell. A backtick (`) at the end of a line continues the command on the next line. Use new output names, otherwise a finished run is detected as complete.")
S.append(KeepTogether([Paragraph("<br/>".join(x.replace("  ", "&#160;&#160;") for x in [
    "# open-shell analysis",
    "wsl -d Ubuntu -- bash ./w.sh python shell_analysis_6x6.py",
    "# first half-filled run (default settings)",
    "wsl -d Ubuntu -- bash ./w.sh python train_6x6.py --out runs/new_hf --ne 18",
    "# corrected half-filled chain",
    "wsl -d Ubuntu -- bash ./w.sh python train_6x6.py --out runs/new_hf2 --ne 18 `",
    "  --init runs/new_hf/stageA_sr.msgpack --adam 0 --sr 200 350 500 `",
    "  --lr_sr 0.05 --diag_shift 1e-2 --spin_pen 0.1 --seed 21",
    "# main doped run",
    "wsl -d Ubuntu -- bash ./w.sh python train_6x6.py --out runs/new_doped --ne 16 `",
    "  --adam 300 --sr 200 300 450 --lr_sr 0.05 --diag_shift 1e-2 --spin_pen 0.1 --seed 31",
    "# measurements",
    "wsl -d Ubuntu -- bash ./w.sh python eval_6x6.py --run runs/new_hf2",
    "wsl -d Ubuntu -- bash ./w.sh python spin_check.py --run runs/new_hf2 --n 4096"]), code)]))
p("The report itself needs only the separate reporting environment and does not use the GPU:")
S.append(Paragraph("wsl -d Ubuntu -- bash -lc '~/report_env/bin/python make_report_6x6.py'", code))

# ================================================================ 16. references
H("16. References", 85)
p("Reference values are those recorded in the lab notes. Table IV of source 1 was also read directly while preparing this document; the other sources were not re-checked at that stage.", small)
tbl([["#", "Source", "Used for"],
     ["1", "Qin, Shi, Zhang, Phys. Rev. B 94, 085103 (2016); arXiv:1605.09421, Table IV", "Half-filled 6×6 AFQMC E, P, K"],
     ["2", "arXiv:cond-mat/9809040 (value taken from the text)", "CPMC, (16,16), U/t = 8"],
     ["3", "LeBlanc et al. (2015); arXiv:1505.02290", "Thermodynamic-limit background"],
     ["4", "Huang, Ou, Ozolins, Neural Network Backflow with Low-Rank Multi-Determinant Updates; arXiv:2609.26544 (2026)", "6×6 half filling, U/t = 8"],
     ["5", "Zhou, Zhou, Liu, Locality-Induced Hierarchical Backflow Wavefunctions; arXiv:2606.00924 (2026)", "6×6 half filling, relative errors"],
     ["6", "Du, Chen, Chan; arXiv:2506.08329", "Mentioned only: open boundaries, not comparable"]], (.05, .65, .3), pad=2)


def deco(cv, d):
    cv.saveState(); cv.setFont("S", 8.5); cv.setFillColor(HexColor(INK2)); cv.drawString(20 * mm, 11 * mm, "6×6 Hubbard model with a neural quantum state"); cv.drawRightString(A4[0] - 20 * mm, 11 * mm, str(d.page)); cv.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, title="A neural network for the 6×6 Hubbard model", author="", subject="Neural quantum state simulation report")
doc.addPageTemplates(PageTemplate("p", [Frame(20 * mm, 18 * mm, W, A4[1] - 34 * mm, 0, 0, 0, 0)], onPage=deco)); doc.build(S)

import pymupdf
Dp = pymupdf.open(OUT)
txt = "".join(g.get_text() for g in Dp); cm = fm.get_font(F + "segoeui.ttf").get_charmap()
print(len(Dp), "pages ->", OUT, "and", PNG)
print("missing glyphs:", sorted({c for c in txt if ord(c) > 32 and ord(c) not in cm}), "; unicode sub/superscripts:", sorted({c for c in txt if 0x2070 <= ord(c) <= 0x209F or c in "²³¹"}))
print("PENDING ITEMS:" if PENDING else "PENDING ITEMS: none")
for x in PENDING: print("  -", x)
