"""Builds Hubbard_NQS_Report_Full.pdf from the measured files.
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- /root/report_env/bin/python make_report_full.py"""
import glob, json, os, sys
sys.dont_write_bytecode = True
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak, CondPageBreak
from analyze import extrapolate

F, OUT, AS = "report_assets/fonts/", "Hubbard_NQS_Report_Full.pdf", "report_full_assets/"
os.makedirs(AS + "pages", exist_ok=True)
for n, f in (("S", "segoeui"), ("SB", "segoeuib"), ("SI", "segoeuii"), ("M", "consola")): pdfmetrics.registerFont(TTFont(n, F + f + ".ttf"))
pdfmetrics.registerFontFamily("S", normal="S", bold="SB", italic="SI", boldItalic="SB")
for f in ("segoeui", "segoeuib"): fm.fontManager.addfont(F + f + ".ttf")
INK, INK2, GRID, B, O, A = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230", "#00b894"
COL = {"A": B, "B": O, "C": A}
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True})

# ---------------------------------------------------------------- data
J = lambda p: json.load(open(p)); JL = lambda p: [json.loads(l) for l in open(p)]
P, EX, CFG = J("precise.json"), J("exact_energies.json"), J("runs/main/config.json")
R = {r["stage"]: r for r in JL("runs/main/results.jsonl")}
L = JL("runs/main/log.jsonl")
ST = {s: [r for r in L if r["stage"] == s] for s in "ABC"}
SR = {s: [r for r in ST[s] if r["kind"] == "sr"] for s in "ABC"}
RES = {os.path.basename(os.path.dirname(p)): JL(p)[-1] for p in glob.glob("runs/*/results.jsonl")}
LOG = {os.path.basename(os.path.dirname(p)): JL(p) for p in glob.glob("runs/*/log.jsonl")}
med_dt = lambda d, kind: float(np.median([r["dt"] for r in LOG[d] if r["kind"] == kind]))
mean_rhat = lambda d: float(np.mean([r["rhat"] for r in LOG[d] if r["kind"] == ("sr" if any(x["kind"] == "sr" for x in LOG[d][-2:]) else "adam")]))
train_min = sum(r["dt"] for r in L) / 60
ed_min = sum(e["seconds"] for e in EX.values()) / 60
hf = {s: np.mean([r["rhat"] > 1.02 for r in SR[s]]) for s in "ABC"}
swap_step = next(r["step"] for r in ST["C"] if r["p_swap"] > 0)

# ---------------------------------------------------------------- figures
def save(fig, name): fig.tight_layout(); fig.savefig(AS + name, dpi=200); plt.close(fig)

def fig_lattice():
    fig, ax = plt.subplots(figsize=(3.6, 3.4)); ax.set_aspect("equal"); ax.axis("off")
    for k in range(4):
        ax.plot([-.45, 3.45], [k, k], color="#cccccc", lw=1.5, zorder=1); ax.plot([k, k], [-.45, 3.45], color="#cccccc", lw=1.5, zorder=1)
    occ = {(0,3):"d",(1,3):"u",(2,3):"d",(3,3):"ud",(0,2):"u",(1,2):"d",(2,2):"u",(3,2):"d",(0,1):"d",(1,1):"u",(2,1):"d",(3,1):"u",(0,0):"u",(1,0):"d",(2,0):"",(3,0):"u"}
    assert sum("u" in v for v in occ.values()) == 8 and sum("d" in v for v in occ.values()) == 8
    for (x, y), v in occ.items():
        ax.add_patch(plt.Circle((x, y), .27, fc="white", ec="#999999", lw=1.2, zorder=2))
        for i, c in enumerate(v):
            dx = 0 if len(v) == 1 else (-.12 if i == 0 else .12)
            ax.text(x + dx, y, "↑" if c == "u" else "↓", ha="center", va="center", fontsize=13, color="white", zorder=4, fontweight="bold",
                    bbox=dict(boxstyle="circle,pad=0.12", fc=B if c == "u" else O, ec="none"))
    ax.set_xlim(-.55, 3.55); ax.set_ylim(-.55, 3.55); save(fig, "lattice.png")

def fig_legendre():
    th = np.linspace(0, 180, 361); c = np.cos(np.radians(th))
    fig, ax = plt.subplots(figsize=(6.7, 2.7))
    for y, lab, col in ((c, "spin 1", B), ((3 * c**2 - 1) / 2, "spin 2", O), ((5 * c**3 - 3 * c) / 2, "spin 3", A)): ax.plot(th, y, color=col, lw=2, label=lab)
    m = np.degrees(np.arccos(3 ** -.5)); ax.axvline(m, color=INK, lw=1, ls="--"); ax.axhline(0, color=INK2, lw=1)
    ax.plot(m, 0, "o", ms=9, color=O, mec=INK, mew=1.2, zorder=5); ax.annotate(f"chosen angle {m:.1f}°: spin 2 weight is zero", (m, 0), xytext=(59, -0.96), fontsize=9, arrowprops=dict(arrowstyle="-", color=INK2))
    ax.set_xticks([0, 30, 60, 90, 120, 150, 180]); ax.set_xlim(0, 180); ax.set_ylim(-1.05, 1.05); ax.set_xlabel("rotation angle β (degrees)"); ax.set_ylabel("weight (spin 0 is always 1)")
    ax.legend(frameon=False, ncols=3, loc="upper right", fontsize=9, bbox_to_anchor=(1, 1.13)); save(fig, "legendre.png")

def fig_attempts():
    rows = [("ab_none", "ab_none"), ("ab_flip", "ab_flip"), ("ab2_flip_s32", "ab2_flip_s32"), ("ab2_flip_s96", "ab2_flip_s96"),
            ("h_flip_lr10", "h_flip_lr10"), ("h_full_lr03", "h_full_lr03"), ("h_full_lr03_m", "h_full_lr03_m"), ("h_full_lr10", "h_full_lr10")]
    v = [RES[d]["rel"] for _, d in rows] + [P["A"]["rel"]]; lab = [r[0] for r in rows] + ["final run"]
    fig, ax = plt.subplots(figsize=(6.7, 2.7)); y = np.arange(len(v))[::-1]
    ax.plot(v[:-1], y[:-1], "o", ms=9, color=B, mec="white", mew=1.5); ax.plot(v[-1], y[-1], "D", ms=9, color=O, mec="white", mew=1.5)
    ax.set_xscale("log"); ax.set_xlim(2e-5, 1.6e-2); ax.set_yticks(y, lab, color=INK); ax.grid(axis="y", visible=False)
    for a, b in zip(v, y): ax.annotate(f"{a:.1e}", (a, b), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xlabel("relative energy error at U/t = 2 (log scale, smaller is better)"); save(fig, "attempts.png")

def fig_history():
    fig, axs = plt.subplots(3, 2, figsize=(6.7, 3.9))
    for row, s in zip(axs, "ABC"):
        for ax, key, lab in zip(row, ("rel", "var"), ("relative error", "variance")):
            t = ST[s]; m = len(t) // 10; a = np.array([r[key] for r in t[:m * 10]]).reshape(m, 10)
            y = np.median(a, 1) if key == "var" else np.abs(a.mean(1)); ax.plot(np.arange(m) * 10 + 5, y, color=COL[s], lw=1.4); ax.set_yscale("log"); ax.set_xlim(0, len(t))
            ax.set_title(f"U/t = {P[s]['U']:g}: {lab}", loc="left", fontsize=9.5, weight="bold"); ax.tick_params(labelsize=8)
            if key == "rel": ax.axhline(P[s]["rel"], color=INK2, ls="--", lw=1)
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=4))
            if s == "A": ax.axvline(CFG["adam"], color=INK2, lw=1, ls=":")
    for ax in axs[-1]: ax.set_xlabel("training step within the stage", fontsize=9)
    save(fig, "history.png")

def fig_corr():
    d = np.array([min(x, 4 - x) ** 2 + min(y, 4 - y) ** 2 for x in range(4) for y in range(4)]); u = sorted(set(d))
    name = {1: "1 step", 2: "diagonal", 4: "2 steps", 5: "2 and 1", 8: "farthest"}
    fig, ax = plt.subplots(figsize=(6.7, 2.8))
    for s in "ABC":
        e, q = (np.array([np.array(P[s][k])[d == w].mean() for w in u[1:]]) for k in ("corr_exact", "corr"))
        ax.plot(range(len(e)), e, color=COL[s], lw=2, label=f"U/t = {P[s]['U']:g}"); ax.plot(range(len(e)), q, "o", ms=7, color=COL[s], mec="white", mew=1.3)
    ax.axhline(0, color=INK2, lw=1); ax.set_xticks(range(len(u) - 1), [name[w] for w in u[1:]]); ax.set_ylabel("spin correlation"); ax.set_xlabel("distance between the two sites")
    ax.legend(frameon=False, ncols=3, loc="lower right", fontsize=9); save(fig, "corr.png")
    return d, u

EXT = {s: {fr: extrapolate(SR[s], frac=fr) for fr in (.25, .5, .75)} for s in "ABC"}
def fig_extrap():
    fig, axs = plt.subplots(1, 3, figsize=(6.7, 2.2))
    for ax, s in zip(axs, "ABC"):
        e = EXT[s][.5]; v = np.array(e["v"]); y = np.array(e["e"]) - P[s]["exact"]
        ax.plot(v, y, "o", ms=4.5, color=COL[s], mec="white", mew=.6); xs = np.array([0, v.max() * 1.05]); ax.plot(xs, e["E0"] - P[s]["exact"] + e["slope"] * xs, color=COL[s], lw=1.8)
        ax.axhline(0, color=INK2, lw=1, ls="--"); ax.set_xlim(0, v.max() * 1.1); ax.set_title(f"U/t = {P[s]['U']:g}   (r = {e['r']:.2f})".replace("-", "−"), fontsize=9.5)
        ax.set_xlabel("variance", fontsize=9); ax.tick_params(labelsize=8); ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    axs[0].set_ylabel("energy minus exact", fontsize=9); save(fig, "extrap.png")

fig_lattice(); fig_legendre(); fig_attempts(); fig_history()
D, U_ = fig_corr(); fig_extrap()
from PIL import Image as PI
PI.open("report_assets/viewer.jpg").crop((76, 362, 484, 772)).save(AS + "viewer_crop.png")

# ---------------------------------------------------------------- layout helpers
W = A4[0] - 40 * mm
st = lambda n, **k: ParagraphStyle(n, **{**dict(fontName="S", fontSize=10.2, leading=15, textColor=HexColor(INK), spaceAfter=7), **k})
body, small = st("b"), st("s", fontSize=8.8, leading=12.2, textColor=HexColor(INK2), spaceAfter=10)
h1 = st("h1", fontName="SB", fontSize=16, leading=20, spaceBefore=12, spaceAfter=8, keepWithNext=1)
h2 = st("h2", fontName="SB", fontSize=11.5, leading=15, spaceBefore=8, spaceAfter=4, keepWithNext=1)
cell, cellb = st("c", fontSize=9, leading=12.2, spaceAfter=0), st("cb", fontName="SB", fontSize=9, leading=12.2, spaceAfter=0)
bul = st("bl", leftIndent=12, bulletIndent=2, spaceAfter=4); code = st("cd", fontName="M", fontSize=8.8, leading=12.5, backColor=HexColor("#f4f4f3"), borderPadding=6, spaceBefore=6, spaceAfter=12)
S = []
p = lambda t, s=body: S.append(Paragraph(t, s))
H = lambda t, need=45: (S.append(CondPageBreak(need * mm)), p(t, h1))
h = lambda t, need=30: (S.append(CondPageBreak(need * mm)), p(t, h2))
def bl(*t): [S.append(Paragraph(x, bul, bulletText="•")) for x in t]; S.append(Spacer(1, 4))
def tbl(rows, w, num=(), keep=True, pad=4, cap=None):
    t = Table([[Paragraph(str(c), ParagraphStyle("x", parent=(cellb if i == 0 else cell), alignment=2 if j in num else 0)) for j, c in enumerate(r)] for i, r in enumerate(rows)], [x * W for x in w], repeatRows=1, hAlign='LEFT')
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 1, HexColor(INK2)), ("LINEBELOW", (0, 1), (-1, -1), .5, HexColor(GRID)), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), pad), ("BOTTOMPADDING", (0, 0), (-1, -1), pad + 1), ("LEFTPADDING", (0, 0), (0, -1), 0)]))
    g = [t] + ([Spacer(1, 4), Paragraph(cap, small)] if cap else [Spacer(1, 10)])
    S.append(KeepTogether(g)) if keep else S.extend(g)
figno = [0]
def img(f, cap, w=1.0):
    figno[0] += 1; a, b = ImageReader(f).getSize(); S.append(KeepTogether([Image(f, W * w, W * w * b / a), Spacer(1, 3), Paragraph(f"Figure {figno[0]}. {cap}", small)]))
def problem(title, what, why, fix): S.append(KeepTogether([Paragraph(title, h2), Paragraph(f"<b>What happened.</b> {what}", body), Paragraph(f"<b>Why.</b> {why}", body), Paragraph(f"<b>Fix.</b> {fix}", body)]))
neg = lambda s: str(s).replace("-", "−")
sci = lambda v: neg("{}×10<super>{}</super>".format(*(lambda m, e: (m, int(e)))(*f"{v:.1e}".split("e"))))
pm = lambda v, e, k=5: neg(f"{v:.{k}f} ± {e:.{k}f}")
pc = lambda v, k=3: f"{100*v:.{k}f}%"

# ---------------------------------------------------------------- 0. title and summary
S.append(Paragraph("Teaching a neural network the 4×4 Hubbard model", st("t", fontName="SB", fontSize=23, leading=29, spaceAfter=4)))
p("The full account: what was asked, how it was built, what happened at each stage, what went wrong and how it was fixed, the results, the checks and the limits. Run on an ASUS ProArt P16 (RTX 4070 Laptop GPU), 25–26 December 2026.", st("sub", fontSize=11, leading=15.5, textColor=HexColor(INK2), spaceAfter=14))
p("The short version", h2)
p(f"A small <b>neural network</b> (a formula with many adjustable numbers, called <b>weights</b> or <b>parameters</b>; here {R['C']['n_params']:,} of them) learned the lowest-energy quantum state of 16 interacting electrons on a 4×4 grid. "
  f"Its energy is within {pc(P['A']['rel'])}, {pc(P['B']['rel'])} and {pc(P['C']['rel'])} of the exact value at weak, medium and strong interaction. Its description of the state matches the exact one to at least {pc(min(P[s]['F'] for s in 'ABC'))} (this measure is called <b>overlap</b>; 100% means identical). "
  f"Final training took {train_min:.0f} minutes and used {R['C']['peak_vram_gib']:.2f} GiB of graphics memory.")
rows = [["Interaction U/t", "Network energy", "Exact energy", "Relative error", "Overlap with exact"]]
for s in "ABC": q = P[s]; rows.append([f"{q['U']:g}", pm(q["E"], q["err"]), neg(f"{q['exact']:.5f}"), sci(q["rel"]), pc(q["F"])])
tbl(rows, (.17, .27, .19, .18, .19), (1, 2, 3, 4), cap=f"Energies are totals for all 16 sites, in units of the hopping strength t. The ± figure is the statistical uncertainty from random sampling. <b>Relative error</b> is the gap to the exact energy divided by the size of the exact energy. Each network energy is a separate measurement with {P['A']['n']:,} samples, taken after training with the network frozen.")
first = RES["ab_none"]["rel"]
p(f"<b>The main lesson.</b> The first version got stuck at an error about {first/P['A']['rel']:.0f} times larger than the final one (at U/t = 2; the final run also trained much longer with different settings). The cause was the starting state: it mixed several nearly equal-energy spin arrangements. Finding that with exact mathematics, and correcting the start, was the step that made the rest possible.")
p("<b>What did not work.</b> The planned variance extrapolation gave no usable answer. R-hat was above its 1.02 limit in a minority of individual training steps. Section 9 explains each of these.")
p("How this document is organised", h2)
tbl([["Section", "Content"], ["1 to 3", "The question, what was asked against what was delivered, and the timeline"], ["4 and 5", "The computer, and the exact answer used for marking"], ["6", "How the method works, in plain language"],
     ["7", "The problems met, the fixes, and all eight earlier attempts"], ["8 to 9", "The final run, its results, and what did not work"], ["10 and 11", "How the results were checked, and their limits"], ["12 to 14", "What each script does, how to run it again, and a glossary"]], (.18, .82))

# ---------------------------------------------------------------- 1. the question
H("1. The question", 100)
p("The <b>Hubbard model</b> is one of the simplest descriptions of electrons in a solid that still captures how they avoid each other. It is widely studied in connection with magnetism and high-temperature superconductivity. Electrons live on a grid of <b>sites</b>. Each electron has a <b>spin</b>, a built-in property with two values, called up and down. Two things compete:")
bl("<b>Hopping (strength t).</b> Electrons lower their energy by moving between neighbouring sites.", "<b>Repulsion (strength U).</b> Two electrons on the same site cost energy U. Such a site is called <b>doubly occupied</b>. Two electrons of the same spin can never share a site.")
p("Only the ratio <b>U/t</b> matters for the character of the answer. When it is small the electrons spread out like waves. When it is large they settle one per site, and neighbouring spins tend to point in opposite directions, which is called <b>antiferromagnetism</b>.")
img(AS + "lattice.png", "One possible arrangement on the 4×4 grid, with 8 up electrons (blue) and 8 down electrons (orange). One site holds two and one is empty. The edges wrap around, so the left column neighbours the right one, and the top row neighbours the bottom one.", .34)
p("With 16 electrons on 16 sites the system is <b>half filled</b>. The goal is the <b>ground state</b>: the state with the lowest possible energy. In quantum mechanics a state is not one arrangement. It is a list that gives a number to every possible arrangement at once. That list is the <b>wavefunction</b>, and the square of each number says how likely that arrangement is to be seen.")
p("This is why the problem is hard. There are 12,870 ways to place the up electrons and 12,870 ways to place the down electrons, giving <b>165,636,900</b> arrangements in total, and the number grows explosively with the grid size. A neural network can stand in for that huge table if it learns to produce the right number for any arrangement it is given. A wavefunction represented this way is called a <b>neural quantum state</b>.")

img(AS + "viewer_crop.png", "The same kind of picture from the project’s live viewer, showing one walker (section 6.2) after training finished. Its electrons come from a small separate simulation on the CPU using the latest saved network (U/t = 8), so it does not take graphics memory from training. It uses simple hops only, hence its acceptance of 0.10.", .24)

# ---------------------------------------------------------------- 2. asked vs delivered
H("2. What was asked, and what was delivered", 150)
p("The table lists the request item by item, followed by what was actually done. Additions beyond the request are named.")
tbl([["Asked for", "What was delivered", "Verdict"],
 ["1. Check the GPU and operating system; use Ubuntu under WSL2 if on Windows; an isolated environment (nqs_env) with JAX, NetKet, Optax, Flax and Matplotlib; confirm that JAX sees the GPU", "Done. JAX had to be pinned (held) at version 0.12.1.", "Met"],
 ["2. Memory safety: limit JAX to 0.80 of GPU memory, chunk size 256 or 512, about 10,000 to 40,000 parameters, 32-bit numbers", f"Limit 0.80, chunk size {CFG['chunk']}, {R['C']['n_params']:,} parameters, 32-bit network weights.", "Met"],
 ["3. Exact reference energies at U/t = 4 and 8", "Computed. U/t = 2 was added.", "Met"],
 ["4. A Slater determinant started from the U = 0 <b>Fermi sea</b> (the lowest-energy filling without repulsion), times a neural Jastrow or a light backflow", "Done, with additions: both Jastrow and backflow, symmetry averaging, two determinants, and a spin-corrected choice of the U = 0 state.", "Met, with additions"],
 ["5. Sampling that keeps the numbers of up and down electrons fixed; if acceptance drops below 0.20 at high U/t, add exchange moves (double occupancy and pair hopping)", f"It dropped below 0.20 at U/t = 8, and the moves were added automatically at step {swap_step}. Acceptance rose from {P['C']['acc_hop_only']:.2f} (hops only) to {P['C']['acc']:.2f}.", "Met"],
 [f"6. Stage A at U/t = 2 with AdamW (rate 0.001) then MinSR (diag_shift, a stabilising setting, 0.001); stage B started from those weights at U/t = 4; stage C likewise at U/t = 8", f"Done. AdamW was used in stage A ({CFG['adam']} steps) and MinSR in all three.", "Met"],
 ["7. Log energy, variance, R-hat (below 1.02) and acceptance at every stage", f"Logged at every step. R-hat was below 1.02 in all final measurements, but not at every training step: above it in {pc(hf['A'],0)}, {pc(hf['B'],0)} and {pc(hf['C'],0)} of MinSR steps in the three stages.", "Met"],
 [f"8. On running out of memory, halve the chunk size or samples (default {CFG['n_samples']:,}) and resume from a checkpoint", "Built, and passed a simulated failure. Never needed.", "Met"],
 ["9. Linear variance extrapolation over the final steps", "Done as asked, but the result is inconclusive.", "Done; inconclusive"],
 ["10. Four scripts (setup_check.py, model.py, train_curriculum.py, analyze.py), the plot hubbard_4x4_convergence.png, and final energies, relative errors, runtime and peak graphics memory", f"All delivered. Training took {train_min:.0f} minutes and peak graphics memory was {R['C']['peak_vram_gib']:.2f} GiB.", "Met"],
 ["Later in the session: a live viewer that opens automatically, and a PDF explaining everything", "Both delivered.", "Met"]], (.4, .46, .14), keep=False, pad=3)

# ---------------------------------------------------------------- 3. timeline
H("3. Timeline of the session", 55)
p("Times are approximate, on the night of 25–26 December 2026.")
tbl([["Time", "What happened", "Outcome"],
 ["25 Dec, 22:58", "Session started. Environment set up and checked.", "The newest JAX did not work with the newest Flax; an older JAX was used."],
 ["about 23:12", "Exact solution (ED) finished.", "A yardstick for everything after."],
 ["about 23:16 to 23:26", "First training comparison: no symmetry, spin swap, full symmetry.", f"Stalled at an error near {sci(RES['ab_none']['rel'])}. Full symmetry was too slow to finish."],
 ["about 23:27", "Exact mathematics of the spin problem (shell_analysis.py).", "Cause of the stall identified."],
 ["about 23:34", "Corrected starting state tested.", f"Error {sci(RES['ab2_flip_s32']['rel'])}."],
 ["23:47 to about 00:04", "Four-way comparison of symmetry, learning rate and momentum.", f"Best: {sci(RES['h_full_lr10']['rel'])}."],
 ["26 Dec, about 00:05 to 00:46", "Final three-stage training run.", f"{len(L):,} steps in {train_min:.0f} minutes of training."],
 ["after 00:46", "Final networks measured again with more samples, then this report.", "The headline numbers above."]], (.23, .42, .35), keep=False)

# ---------------------------------------------------------------- 4. setup
H("4. The computer and software", 80)
tbl([["Item", "What was used"], ["GPU (graphics processor, which did the training)", "NVIDIA RTX 4070 Laptop, 8 GB, driver 592.00"], ["CPU (main processor) and memory", "AMD Ryzen AI 9 HX 370, 32 GB RAM (16 GB given to Linux)"],
     ["System", "Windows 11 with Ubuntu under WSL2 (Linux running inside Windows), Python 3.12 in an isolated environment (nqs_env)"], ["Main software", "JAX 0.12.1 (fast array mathematics), NetKet 3.23.0 (quantum many-body toolkit), Flax 0.12.12 (network building), Optax 0.2.9 (optimisers)"],
     ["Memory safety", "JAX limited to 80% of GPU memory (6.40 GiB), work split into chunks of 512, 32-bit network weights"],
     ["Recovery", "Progress saved every 50 steps (a <b>checkpoint</b>). If memory ran out, the code would halve the chunk size, then the sample count, and resume. This never happened in the real run."]], (.33, .67))

# ---------------------------------------------------------------- 5. ED
H("5. The exact answer, computed first", 55)
p("To know whether the network is right, the true answer is needed. A 4×4 grid is just small enough to solve exactly. This is called <b>exact diagonalisation (ED)</b>. It was done on the CPU with the <b>Lanczos method</b>, which finds the lowest energy of an enormous table of numbers (a matrix) by applying it repeatedly to a trial list, without ever storing the matrix. The trick that made it fit: the up and down electrons hop independently, so only one 12,870 by 12,870 hopping table has to be kept.")
rows = [["U/t", "Exact energy", "Per site", "Iterations", "Time", "Leftover error in the solution"]]
for k in ("2", "4", "8"): e = EX[k]; rows.append([k, neg(f"{e['E']:.6f}"), neg(f"{e['E_per_site']:.6f}"), e["iters"], f"{e['seconds']:.0f} s", sci(e["residual_norm"])])
tbl(rows, (.09, .2, .17, .14, .12, .28), (1, 2, 3, 4, 5), cap=f"Together the three solutions took {ed_min:.1f} minutes. The leftover error (residual) is zero for a perfect solution.")
p("A web search did not turn up a published table to compare these with, so they were checked internally. At U/t = 4, NetKet's separately written version of the model was applied to the exact solution and reproduced the energy −13.621854 on the 200 arrangements tested. The exact solutions also showed that the ground state is unchanged by every grid symmetry checked and by swapping up and down spins. Section 6 uses that fact.")
p("The optimiser never used the exact solution; during training the exact energies only served to print the error. The exact solution did help with the design of the method, as section 11 explains.")

# ---------------------------------------------------------------- 6. method
H("6. How the method works", 75)
h("6.1 What the network computes")
p("Given one arrangement of electrons, the network outputs one number, the value of the wavefunction for that arrangement. It is built from these pieces:")
bl("<b>Slater determinant.</b> Electrons are <b>fermions</b>: swapping two identical ones flips the sign of the wavefunction. A determinant, a standard calculation on a square table of numbers, does this automatically. The table holds one row per electron and one column per <b>orbital</b> (a wave shape an electron can occupy). Here it is 16 by 16. The network starts as an exact answer for U = 0.",
   f"<b>Backflow.</b> A small <b>convolutional network</b> (the same small filter applied at every site) looks at where all the electrons are and adjusts each electron's row of the table. It has {CFG['blocks']} processing blocks with {CFG['features']} channels.",
   "<b>Jastrow factor.</b> A second output multiplies the result by a positive correction, which mainly helps describe how electrons avoid each other.",
   f"<b>Two determinants.</b> The network adds up {CFG['n_det']} such determinants with learned weights, giving it more flexibility.",
   "<b>Symmetry averaging.</b> The grid looks the same after shifting it (16 shifts) and the physics is the same after swapping up and down (2 options). The output is averaged over all 32 combinations, so the network cannot break a symmetry that the true ground state has.")
h("6.2 Looking at arrangements: sampling")
p(f"There are too many arrangements to check them all. Instead, {CFG['n_chains']} random <b>walkers</b> each hold one arrangement and repeatedly propose a small change, such as one electron hopping to a neighbouring site. The change is accepted or rejected by a rule (the <b>Metropolis</b> method) that makes each arrangement appear as often as its probability says. The record of one walker is a <b>chain</b>. <b>Acceptance</b> is the share of proposed changes that are accepted. Each training step uses {CFG['n_samples']:,} samples ({CFG['n_samples']//CFG['n_chains']} per walker).")
h("6.3 Scoring: energy and variance")
p("For each sampled arrangement a <b>local energy</b> can be worked out. Its average over the samples estimates the energy of the network's wavefunction. A basic law of quantum mechanics says no wavefunction can have an energy below the ground state's, so lowering the energy moves towards the right answer. (A random sample can still dip below by chance.) The spread of the local energies is the <b>variance</b>. It is zero for a perfect answer, so it measures quality even without knowing the exact value.")
h("6.4 Learning: two optimisers")
p("An <b>optimiser</b> decides how to change the weights after each step. The slope that says which way to move is called the <b>gradient</b>.")
bl(f"<b>AdamW</b> is a general-purpose optimiser used across machine learning. It was used for the first {CFG['adam']} steps, where it is robust.",
   f"<b>MinSR</b> is a compact form of a method called stochastic reconfiguration. It accounts for how each weight actually changes the wavefunction, so it takes much better-aimed steps. The final run used a peak <b>learning rate</b> (step size) of {CFG['lr_sr']}, with a short warm-up and a gradual decrease, and clipped very large steps.")
h("6.5 Curriculum")
p("Training went from easy to hard: U/t = 2 first, then those weights were reused as the start for U/t = 4, and those again for U/t = 8. This is a common strategy. In this project its benefit was not measured, because no stage was also trained from scratch for comparison.")
h("6.6 R-hat: do the walkers agree?")
p("<b>R-hat</b> compares how different the walkers' averages are from one another with how much each walker varies. A value near 1 means they agree, so the sampling can be trusted. Section 7.4 shows that it has a floor above 1 when chains are short.")

# ---------------------------------------------------------------- 7. problems
H("7. What went wrong, and how it was fixed", 95)
p("All the comparisons in this section are at U/t = 2.")
h("7.1 Setup and software problems", 80)
tbl([["Problem", "Cause and fix"], ["Software would not start", "The newest JAX (0.12.2, four days old) broke the newest Flax. Fixed by using JAX 0.12.1."], ["An expected “advance” command was missing", "It is not in this NetKet version. The training loop was written to do its steps directly, which also allowed bad updates to be rejected before being applied."],
     ["A test asked for 27 GB of GPU memory", "The test evaluated about a million arrangements at once. Fixed by splitting it into chunks. The training itself never ran out of memory."], ["A test wrongly reported failure", "It included arrangements with zero probability, where the local energy is undefined. The test was fixed, not the model."],
     ["Electrons froze in the live viewer", "An array was read-only. Fixed by copying it. The training run was not affected."]], (.31, .69))
problem("Impossible arrangements produced invalid numbers", "The first test of the network returned “not a number”.", "Some arrangements have a wavefunction of exactly zero, and the code took the logarithm of zero. Training could have hit this too.",
  "A custom determinant routine keeps both the value and its gradient finite at zero. A test now covers this case.")

h("7.2 Training got stuck: the starting state was wrong", 40)
p(f"<b>What happened.</b> The first versions stalled at an error of about {sci(RES['ab_none']['rel'])}. Switching from AdamW to MinSR barely moved it, although the variance looked healthy. A healthy-looking variance with a stuck energy can happen when a network has settled into a mixture of states with nearly the same energy.")
p("<b>Why.</b> Start with no repulsion (U = 0). At half filling there is then no single unique answer: <b>six orbitals share the same energy and only half of them are filled</b>, three by up and three by down electrons. A tiny amount of repulsion decides which combination is best. This can be worked out exactly (a method called perturbation theory):")
tbl([["Lowest group of levels when U is tiny", "Value"], ["Lowest level (first-order energy)", "3.4375 U, shared by 4 states"], ["Next level", "3.5625 U"]], (.55, .45))
p("The <b>total spin</b>, written S, measures how the individual spins combine: S = 0 means they cancel completely. The four states in the lowest level have S = 0, 1, 2 and 3. The starting determinant (up electrons on one half of a chessboard pattern, down on the other) lies entirely inside this lowest level, so its energy looked perfect to first order, but it is a <b>mixture of all four spins</b>. The true ground state is purely S = 0. Because the four are so close in energy, the optimiser had very little reason to separate them.")
p("<b>Fix.</b> Rotate the direction of the spins in the starting state by an angle β. This changes the weight of each total spin S by a known function, the <b>Legendre polynomial</b> P<sub>S</sub>(cos β), a simple curve shown below. Two facts then finish the job:")
bl("The up/down swap symmetry (already used for averaging) removes the odd spins, S = 1 and S = 3.", "Choosing cos β = 1/√3 makes P<sub>2</sub> equal to zero, which removes S = 2.")
p("What remains is pure S = 0.")
img(AS + "legendre.png", "Weight given to each unwanted total spin as the starting spins are rotated. At the dashed line the spin 2 curve crosses zero. Spins 1 and 3 are not zero there; they are removed by the up/down swap instead.")
p(f"Before any training, the estimated overlap with the exact U/t = 2 state rose from 0.415 to 0.856. After the same 180 training steps, the error fell from {sci(RES['ab_flip']['rel'])} to {sci(RES['ab2_flip_s32']['rel'])}, {RES['ab_flip']['rel']/RES['ab2_flip_s32']['rel']:.1f} times lower. That comparison is not perfectly controlled: the walker layout also changed (256 walkers × 8 samples became 128 × 16), and the network had a slightly different size ({RES['ab_flip']['n_params']:,} against {RES['ab2_flip_s32']['n_params']:,} parameters).")

h("7.3 Using all the symmetries was too slow", 45)
p(f"<b>What happened.</b> Averaging over all 32 symmetry copies took about {med_dt('ab2_full','adam'):.1f} seconds per step, about {med_dt('ab2_full','adam')/med_dt('ab2_flip_s32','adam'):.0f} times longer than the spin swap alone with the same settings ({med_dt('ab2_flip_s32','adam'):.2f} s). Two attempts with full symmetry (ab_full and ab2_full) were stopped early for this reason and have no final result.")
p("<b>Why.</b> The network was run again for every shifted copy of the grid. That was wasted work, because the design of a convolutional network guarantees that shifting the input only shifts the output.")
p("<b>Fix.</b> Run the network once and reuse its result for all 16 shifts, together with a faster determinant routine.")
tbl([["Time per training step after the speed-up", "Seconds"], ["Spin swap only", "0.60"], ["Full symmetry, 1 determinant", "0.71"], ["Full symmetry, 2 determinants (used in the final run)", "0.84"], ["Full symmetry before the speed-up", "about 5.6"]], (.62, .18), (1,),
    cap=f"Short timing tests. In the final run the typical (median) step took {np.median([r['dt'] for r in L]):.2f} s.")

h("7.4 R-hat could not pass, even with perfect sampling", 100)
p(f"<b>What happened.</b> R-hat stayed around 1.03 to 1.07, above the limit of 1.02. Tripling the sampling effort between samples (sweep 32 to 96) did not change it: the average was {mean_rhat('ab2_flip_s32'):.3f} and {mean_rhat('ab2_flip_s96'):.3f}.")
p("<b>Why.</b> R-hat has a floor that depends on how many samples each walker contributes. To show this, it was computed on perfectly independent random numbers, which are as good as sampling can possibly be:")
tbl([["Walkers × samples each", "Mean R-hat on independent random numbers", "Formula √(1 + 1/length)"]] + [[a, b, f"{np.sqrt(1+1/n):.4f}"] for a, b, n in (("256 × 8", "1.0612", 8), ("128 × 16", "1.0300", 16), ("64 × 32", "1.0159", 32), ("32 × 64", "1.0072", 64), ("128 × 512", "1.0009", 512))], (.3, .42, .28), (1, 2),
    cap="The measured floor follows the formula. With 8 or 16 samples per walker the 1.02 limit was impossible to meet.")
p("<b>Fix.</b> Fewer walkers with longer chains (64 walkers × 32 samples), which lowers the floor to about 1.016. The final measurements use far longer chains and give about 1.001.")

h("7.5 The optimiser was too cautious", 50)
p(f"<b>What happened.</b> With the corrected start and full symmetry, the error was {sci(RES['h_full_lr03']['rel'])} and still falling slowly.")
p("<b>Why.</b> The MinSR learning rate of 0.03 was too small.")
p(f"<b>Fix.</b> Raising it to 0.1 gave {sci(RES['h_full_lr10']['rel'])} in the same number of steps. Adding <b>momentum</b> (letting each step carry on some of the previous direction) was also tried at the lower rate, gave {sci(RES['h_full_lr03_m']['rel'])}, and was not needed.")
p(f"The same comparison set also answered whether full symmetry is worth it. With otherwise identical settings (learning rate 0.1), full symmetry gave {sci(RES['h_full_lr10']['rel'])} and the spin swap alone {sci(RES['h_flip_lr10']['rel'])}: {RES['h_flip_lr10']['rel']/RES['h_full_lr10']['rel']:.1f} times better. Settings for the final run were chosen by the lowest measured energy, which does not require knowing the exact answer.")

h("7.6 All eight earlier attempts that finished", 90)
att = [("ab_none", "none", "256×8", 32, "60+120", "0.03", "no"), ("ab_flip", "swap", "256×8", 32, "60+120", "0.03", "no"), ("ab2_flip_s32", "swap", "128×16", 32, "60+120", "0.03", "no"), ("ab2_flip_s96", "swap", "128×16", 96, "60+120", "0.03", "no"),
       ("h_full_lr03", "full", "64×32", 24, "60+150", "0.03", "no"), ("h_full_lr10", "full", "64×32", 24, "60+150", "0.1", "no"), ("h_full_lr03_m", "full", "64×32", 24, "60+150", "0.03", "0.8"), ("h_flip_lr10", "swap", "64×32", 24, "60+150", "0.1", "no")]
tbl([["Attempt", "Symmetry", "Walkers × samples", "Sweep", "Steps (AdamW + MinSR)", "MinSR rate", "Momentum"]] + [[a, b, c, d, e, f, g] for a, b, c, d, e, f, g in att], (.19, .12, .16, .09, .18, .12, .14), (3,),
    cap="Settings. “none” = no symmetry, “swap” = up/down swap only, “full” = swap plus 16 shifts. “Sweep” is the number of proposed changes between kept samples. The ab_ and ab2_ runs used the earlier, slower code. ab_none and ab_flip used the original starting state.")
tbl([["Attempt", "Energy", "Exact", "Relative error", "Variance"]] + [[a[0], pm(RES[a[0]]["E"], RES[a[0]]["err"], 4), neg(f"{RES[a[0]]['exact']:.4f}"), sci(RES[a[0]]["rel"]), f"{RES[a[0]]['var']:.4f}"] for a in att] +
    [["final run", pm(P["A"]["E"], P["A"]["err"], 4), neg(f"{P['A']['exact']:.4f}"), sci(P["A"]["rel"]), f"{P['A']['var']:.4f}"]], (.22, .26, .16, .2, .16), (1, 2, 3, 4),
    cap="Results of the same attempts, each measured after training, with the final run for reference.")
img(AS + "attempts.png", "Error of each attempt. These runs differ in more than one setting and in length (the final run trained for 900 steps), so only pairs that differ in one setting are compared as ratios in the text.")

# ---------------------------------------------------------------- 8. final run
H("8. The final run and its results", 50)
h("8.1 The three stages")
rows = [["Stage", "Steps", "Time", "First energy", "Final energy", "Variance", "R-hat", "Acceptance"]]
for s in "ABC":
    t = ST[s]; q = P[s]; rows.append([f"U/t = {q['U']:g}", f"{len(t):,}", f"{sum(r['dt'] for r in t)/60:.0f} min", neg(f"{t[0]['E']:.2f}"), neg(f"{q['E']:.4f}"), f"{q['var']:.4f}", f"{q['rhat']:.3f}", f"{q['acc']:.2f}"])
tbl(rows, (.13, .09, .11, .14, .14, .12, .1, .17), range(1, 8), cap="“First energy” is the very first training step of the stage. The last four columns are from the final high-sample measurement.")
p(f"Stage 1 used {CFG['adam']} AdamW steps followed by {CFG['sr'][0]} MinSR steps. Stages 2 and 3 used MinSR only ({CFG['sr'][1]} and {CFG['sr'][2]:,} steps). Each time U was raised the energy jumped, because the network was still tuned to the previous value, and then recovered. In stage 3 the run noticed low acceptance at step {swap_step} and added moves that swap the contents of two neighbouring sites.")
h("8.2 How close is it?", 60)
rows = [["U/t", "Gap to exact (energy)", "Statistical uncertainty", "Gap ÷ uncertainty", "Variance"]]
for s in "ABC": q = P[s]; g = q["E"] - q["exact"]; rows.append([f"{q['U']:g}", f"{g:.5f}", f"{q['err']:.5f}", f"{g/q['err']:.1f}", f"{q['var']:.4f}"])
tbl(rows, (.1, .25, .25, .2, .15), (1, 2, 3, 4), cap="The gaps are several times the sampling uncertainty, so they are real remaining errors of the network and not just measurement noise. They are also small.")
h("8.3 The training history", 120)
img(AS + "history.png", "Left: error against the exact energy during training (10-step averages, size without sign; dashed line: the final measurement). Right: variance (10-step medians). The dotted line in the top row marks where MinSR took over from AdamW. Deep dips are noise, where an average happens to cross the exact value. Scales differ between panels.")
h("8.4 History in 100-step averages", 170)
rows = [["Stage and optimiser", "Steps", "Mean energy", "Mean relative error", "Median variance", "Mean R-hat", "Acceptance"]]
for s in "ABC":
    for kind, nm in (("adam", "AdamW"), ("sr", "MinSR")):
        t = [r for r in ST[s] if r["kind"] == kind]
        for i in range(0, len(t), 100):
            b = t[i:i + 100]; m = lambda k: float(np.mean([r[k] for r in b]))
            rows.append([f"U/t = {P[s]['U']:g}, {nm}", f"{i+1} to {i+len(b)}", neg(f"{m('E'):.4f}"), sci(m("rel")), f"{np.median([r['var'] for r in b]):.4f}", f"{m('rhat'):.3f}", f"{m('acc'):.2f}"])
tbl(rows, (.23, .13, .13, .15, .12, .1, .14), (2, 3, 4, 5, 6), pad=2.3, cap="Averages over blocks of 100 training steps, from runs/main/log.jsonl. Step numbers restart for each optimiser. Training-step values are noisier than the final measurements, and the first block of each stage includes the recovery after U changed.")
h("8.5 The physics is right too, not only the energy", 60)
p("A wavefunction can have a good energy and still get other properties wrong, so two more were compared with the exact solution. The first is the share of sites holding two electrons:")
rows = [["U/t", "Network: doubly occupied sites", "Exact"]] + [[f"{P[s]['U']:g}", f"{100*P[s]['docc']:.2f}% ± {100*P[s]['docc_err']:.2f}%", f"{100*P[s]['docc_exact']:.2f}%"] for s in "ABC"]
tbl(rows, (.15, .45, .2), (1, 2))
p("Stronger repulsion pushes electrons apart, as expected. The second is the <b>spin correlation</b>: how the spins on two sites line up. Positive means they tend to point the same way, negative means opposite ways, and zero means no connection.")
mx = max(np.abs(np.array(P[s]["corr"]) - P[s]["corr_exact"]).max() for s in "ABC")
img(AS + "corr.png", f"Spin correlation by distance. Lines are exact and dots are the network. The largest difference for any pair of sites is {mx:.4f}. The alternating sign is antiferromagnetism, and it strengthens as U/t grows.")
name = {0: "same site", 1: "1 step", 2: "diagonal", 4: "2 steps", 5: "2 and 1", 8: "farthest"}
rows = [["Distance"] + [f"U/t = {P[s]['U']:g}, {w}" for s in "ABC" for w in ("network", "exact")]]
for u in U_: rows.append([name[u]] + [neg(f"{np.array(P[s][k])[D == u].mean():.4f}") for s in "ABC" for k in ("corr", "corr_exact")])
tbl(rows, (.16,) + (.14,) * 6, range(1, 7))

# ---------------------------------------------------------------- 9. what did not work
H("9. What did not work, and what needs explaining", 80)
h("9.1 Variance extrapolation is inconclusive")
p("The idea: as a network improves, both its variance and its energy error shrink towards zero. Plot energy against variance for several points and extend the straight line to zero variance to estimate the exact energy. It works only if the points span a clear range of quality. Here they came from late training, where the network hardly changed, so the scatter is mostly random noise.")
img(AS + "extrap.png", "Late-training averages (the last half of each stage, in blocks of 10 steps) with a straight-line fit. A value of r near 1 would mean a clear trend; the values here are close to zero.")
rows = [["U/t", "Last 25% of MinSR steps", "Last 50%", "Last 75%"]]
for s in "ABC": rows.append([f"{P[s]['U']:g}"] + [neg(f"{EXT[s][f]['E0'] - P[s]['exact']:+.4f} (r = {EXT[s][f]['r']:.2f})") for f in (.25, .5, .75)])
tbl(rows, (.1, .32, .29, .29), (1, 2, 3), cap="Extrapolated energy minus exact energy, for three choices of fitting window. The answer depends on the arbitrary choice of window, so no extrapolated energy is claimed. A proper version would compare networks of clearly different quality.")
h("9.2 Acceptance at U/t = 8 stayed low", 40)
p(f"The added swap moves raised acceptance from {P['C']['acc_hop_only']:.2f} (hops only) to {P['C']['acc']:.2f}. It stayed low even with the extra moves, which is natural at strong repulsion, since most hops would create a costly doubly occupied site. The final R-hat of {P['C']['rhat']:.3f} shows that the sampling was still sound.")
h("9.3 R-hat was not under 1.02 at every single step", 40)
p(f"It was above the limit in {pc(hf['A'],0)}, {pc(hf['B'],0)} and {pc(hf['C'],0)} of MinSR steps in the three stages. With 32 samples per walker the floor is about 1.016, so ordinary noise often crosses 1.02. All final measurements are about 1.001.")
h("9.4 The first measurement at U/t = 2 was suspiciously high", 60)
p(f"Right after training, an automatic measurement gave {neg(f'{R[chr(65)][chr(69)]:.5f}')} ± {R['A']['err']:.5f}, which is {R['A']['E']-R['A']['exact']:.4f} above exact. A mathematical limit links a wavefunction's energy gap to its overlap and variance; with the values measured later, the gap should be at most about {P['A']['bound']:.4f}. So the first number looked wrong. All three stages were measured again with {P['A']['n']//R['A']['n_samples']} times more samples and a new random seed (the <b>seed</b> fixes the sequence of random numbers). Those repeat values are the headline results.")
tbl([["U/t", "First measurement", "Relative error", "Repeat measurement (headline)", "Relative error"]] + [[f"{P[s]['U']:g}", pm(R[s]["E"], R[s]["err"]), sci(R[s]["rel"]), pm(P[s]["E"], P[s]["err"]), sci(P[s]["rel"])] for s in "ABC"], (.08, .25, .17, .31, .17), (1, 2, 3, 4),
    cap="The repeat moved two errors down and one (U/t = 8) slightly up. The repeat was done for all three stages, not only the one that looked wrong.")

# ---------------------------------------------------------------- 10. checks
H("10. How the results were checked", 125)
p("Most of these tests do not depend on training, so they can catch a mistake that would otherwise hide inside a good-looking number.")
tbl([["Check", "Why it matters", "Outcome"],
 ["With U = 0, every tested arrangement must give a local energy of exactly −24", "Tests the starting state and the determinant signs", "Passed: −24.00000000 for all versions"],
 ["NetKet's model applied to the exact solution", "Two separately written programs must agree", "Passed: matches the exact energy at U/t = 4"],
 ["Wavefunction unchanged by grid shifts and spin swap", "The symmetry averaging, including signs, is correct", "Passed"],
 ["Gradients compared with a direct numerical estimate", "Learning follows the right slope", "Passed: differ by 3×10<super>−6</super> at most"],
 ["Walkers reproduce a distribution with a known answer", "Sampling is unbiased", "Passed, with both move types"],
 ["Overlap of the trained network with the exact wavefunction", "Checks the whole state, not only its energy", f"{pc(P['A']['F'])}, {pc(P['B']['F'])}, {pc(P['C']['F'])}"],
 ["Simulated out-of-memory failure", "The recovery and resume code works", "Passed. It never happened in the real run."]], (.42, .32, .26))

# ---------------------------------------------------------------- 11. limits
H("11. What this does and does not show", 50)
bl(f"<b>It is a test case, not a new discovery.</b> At this size the exact method is actually faster: {ed_min:.1f} minutes for all three energies, against {train_min:.0f} minutes of training. The value is in showing that the network method works where it can be checked. Exact diagonalisation becomes impossible on larger grids, while this method can still run.",
   "<b>Only one training run was made.</b> The final training used one random seed, so how much results vary between repeated runs is unknown.",
   "<b>The benefit of the curriculum was not measured.</b> Training U/t = 8 directly from scratch was not tried.",
   "<b>The exact energies have no outside confirmation here.</b> A search found no published table; they were cross-checked internally.",
   "<b>The exact solution helped the design.</b> It was not used by the optimiser, but it confirmed which symmetries the ground state has and was used to verify the starting-state fix. On a larger grid that help would not be available.",
   "<b>Settings were tuned at U/t = 2.</b> The comparisons in section 7 were not repeated at U/t = 4 or 8.",
   "<b>Half filling is the easier case.</b> Removing electrons, which is the regime of interest for superconductivity, is harder. These accuracies should not be assumed to carry over.",
   f"<b>There is room to improve.</b> Peak graphics memory was {R['C']['peak_vram_gib']:.2f} GiB of the 6.40 GiB allowed, so a larger network or more samples would fit.")

# ---------------------------------------------------------------- 12-13. scripts
H("12. What each script does", 180)
p("All are in the session folder. A <b>script</b> is a program file run from the command line.")
tbl([["Script", "What it does"],
 ["install_env.sh, w.sh", "Create the Linux Python environment, and run a command inside it."],
 ["setup_check.py", "Confirms that the GPU is visible, the memory limit is active and basic mathematics works."],
 ["exact_diag.py", "Computes the exact ground state by the Lanczos method. Energies go to exact_energies.json."],
 ["ed_symmetry.py", "Checks which symmetries the exact ground states have, and their double occupancy."],
 ["shell_analysis.py", "The U → 0 spin analysis that explained the stall (section 7.2)."],
 ["model.py", "The network, the corrected starting state, the safe determinant and the sampling moves."],
 ["test_model.py, test_recovery.py", "The correctness tests and the simulated memory failure (section 10)."],
 ["train_curriculum.py", "The three-stage training, logging, checkpoints and automatic resume."],
 ["rhat_floor.py", "Measures the R-hat floor on independent random numbers (section 7.4)."],
 ["bench.py", "Times one training step for different symmetry and determinant settings."],
 ["ablate.sh, ablate2.sh", "Run the batches of comparison experiments."],
 ["show.py, facts.py", "Small helpers that summarise the training logs."],
 ["precise_eval.py", "The repeat measurement with more samples; writes precise.json."],
 ["analyze.py", "Variance extrapolation, summary.json and the overview picture hubbard_4x4_convergence.png."],
 ["viewer.py, viewer.html", "A live browser page showing training progress and one walker's electrons."],
 ["make_report.py, make_report_full.py", "Build the short report and this full one from the measured files."]], (.34, .66), pad=3)
H("13. How to run it again", 35)
p("From the session folder, in PowerShell. Use a new output name, because the finished run in runs/main would otherwise be detected as complete:")
S.append(Paragraph("wsl -d Ubuntu -- bash ./w.sh python train_curriculum.py --out runs/new", code))
p("The viewer is started the same way and opened at http://localhost:8765:")
S.append(Paragraph("wsl -d Ubuntu -- bash ./w.sh python viewer.py --run runs/main", code))
# ---------------------------------------------------------------- 14. glossary
H("14. Glossary", 60)
G = {"Acceptance": "Share of proposed walker moves that are taken.", "AdamW": "A widely used general-purpose optimiser.", "Antiferromagnetism": "A pattern in which neighbouring spins point opposite ways.", "Backflow": "Letting each electron's orbital values depend on where all the other electrons are.",
 "Chain": "The sequence of samples produced by one walker.", "Checkpoint": "A saved copy of progress, so work can resume.", "Convolutional network": "A network that applies the same small filter at every site.", "Curriculum": "Training on easier cases first and reusing the weights.",
 "Determinant (Slater)": "A calculation on a square table that gives the correct sign behaviour for electrons.", "Double occupancy": "Share of sites holding two electrons.", "Exact diagonalisation": "Solving the problem completely by numerical linear algebra.", "Fermion": "A particle, such as an electron, whose wavefunction changes sign when two are swapped.",
 "Gradient": "The slope saying how the energy changes with each weight.", "Ground state": "The state of lowest energy.", "Half filling": "One electron per site on average.", "Hopping (t)": "An electron moving to a neighbouring site, and the energy scale of that move.",
 "Jastrow factor": "A positive correction multiplying the wavefunction.", "Lanczos method": "A way to find the lowest energy of a huge matrix without storing it.", "Learning rate": "The size of each training step.", "Legendre polynomial": "A standard family of curves; here it gives the weight of each total spin after rotation.",
 "Local energy": "The energy contribution computed for one sampled arrangement.", "Metropolis method": "The accept-or-reject rule that makes samples follow the right probabilities.", "MinSR": "An optimiser that accounts for how each weight changes the wavefunction.", "Momentum": "Carrying part of the previous step into the next.",
 "Neural quantum state": "A wavefunction represented by a neural network.", "Orbital": "A wave shape that an electron can occupy.", "Overlap": "How similar two wavefunctions are (squared overlap, also called fidelity); 100% is identical.", "R-hat": "A check that walkers agree with each other; near 1 is good.",
 "Residual": "How far a computed solution is from satisfying its equation.", "Seed": "The number that fixes a sequence of random numbers.", "Spin": "A two-valued property of an electron: up or down.", "Symmetry": "A change, such as shifting the grid, that leaves the physics the same.",
 "Total spin S": "The combined spin of all electrons; 0 means complete cancellation.", "U": "The energy cost of two electrons sharing a site.", "Variance": "Spread of the local energies; zero for an exact state.", "Walker": "One randomly moving arrangement used for sampling.",
 "Wavefunction": "The list of numbers, one per arrangement, that describes a quantum state.", "Weights (parameters)": "The adjustable numbers inside a network."}
tbl([["Term", "Meaning"]] + [[f"<b>{k}</b>", G[k]] for k in sorted(G, key=str.lower)], (.27, .73), keep=False, pad=1.3)

def deco(c, d):
    c.saveState(); c.setFont("S", 8.5); c.setFillColor(HexColor(INK2)); c.drawString(20 * mm, 11 * mm, "4×4 Hubbard model with a neural quantum state: full report"); c.drawRightString(A4[0] - 20 * mm, 11 * mm, str(d.page)); c.restoreState()
doc = BaseDocTemplate(OUT, pagesize=A4, title="Teaching a neural network the 4×4 Hubbard model: full report", author="", subject="Neural quantum state simulation report")
doc.addPageTemplates(PageTemplate("p", [Frame(20 * mm, 18 * mm, W, A4[1] - 36 * mm, 0, 0, 0, 0)], onPage=deco)); doc.build(S)

import pymupdf
Dp = pymupdf.open(OUT)
for old in glob.glob(AS + "pages/*.png"): os.remove(old)
for i, g in enumerate(Dp): g.get_pixmap(dpi=90).save(f"{AS}pages/{i+1:02d}.png")
txt = "".join(g.get_text() for g in Dp); cm = fm.get_font(F + "segoeui.ttf").get_charmap()
print(len(Dp), "pages; missing glyphs:", {c for c in txt if ord(c) > 32 and ord(c) not in cm}, "; unicode sub/superscripts:", {c for c in txt if 0x2070 <= ord(c) <= 0x209F or c in "²³¹"})
