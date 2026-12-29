"""Builds Hubbard_NQS_Report.pdf from the measured JSON files.  ~/report_env/bin/python make_report.py"""
import json, os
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
from reportlab.platypus import BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak

F = "report_assets/fonts/"
for n, f in (("S", "segoeui"), ("SB", "segoeuib"), ("SI", "segoeuii"), ("M", "consola")): pdfmetrics.registerFont(TTFont(n, F + f + ".ttf"))
pdfmetrics.registerFontFamily("S", normal="S", bold="SB", italic="SI", boldItalic="SB")
for f in ("segoeui", "segoeuib"): fm.fontManager.addfont(F + f + ".ttf")
INK, INK2, GRID, B, O, A = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True})
P, EX = json.load(open("precise.json")), json.load(open("exact_energies.json"))
R = {json.loads(l)["stage"]: json.loads(l) for l in open("runs/main/results.jsonl")}
L = [json.loads(l) for l in open("runs/main/log.jsonl")]
res = lambda d: json.loads(open(f"runs/{d}/results.jsonl").readline())

# ---------------------------------------------------------------- figures
def fig_attempts():
    rows = [("1. First version, no symmetry", "ab_none"), ("2. + spin-flip symmetry", "ab_flip"), ("3. + corrected starting state", "ab2_flip_s32"),
            ("4. + all translations", "h_full_lr03"), ("5. + larger learning rate", "h_full_lr10")]
    v = [res(d)["rel"] for _, d in rows] + [P["A"]["rel"]]; lab = [r[0] for r in rows] + ["6. Final long run"]
    fig, ax = plt.subplots(figsize=(7.2, 2.7), dpi=200); y = np.arange(len(v))[::-1]
    ax.plot(v, y, "o", ms=9, color=B, mec="white", mew=1.5); ax.set_xscale("log"); ax.set_xlim(2e-5, 1.4e-2); ax.set_yticks(y, lab, color=INK); ax.grid(axis="y", visible=False)
    for a, b in zip(v, y): ax.annotate(f"{a:.1e}", (a, b), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xlabel("relative energy error at U/t = 2 (log scale, smaller is better)"); fig.tight_layout(); fig.savefig("report_assets/attempts.png"); plt.close(fig)

def fig_corr():
    d = np.array([min(x, 4 - x) ** 2 + min(y, 4 - y) ** 2 for x in range(4) for y in range(4)]); u = sorted(set(d))
    name = {0: "same\nsite", 1: "1 step", 2: "diagonal", 4: "2 steps", 5: "2 and 1", 8: "farthest"}
    fig, ax = plt.subplots(figsize=(7.2, 2.7), dpi=200)
    for s, c in zip("ABC", (B, O, A)):
        e, q = (np.array([np.array(P[s][k])[d == w].mean() for w in u[1:]]) for k in ("corr_exact", "corr"))
        ax.plot(range(len(e)), e, color=c, lw=2, label=f"U/t = {P[s]['U']:g}"); ax.plot(range(len(e)), q, "o", ms=7, color=c, mec="white", mew=1.3)
    ax.axhline(0, color=INK2, lw=1); ax.set_xticks(range(len(u) - 1), [name[w] for w in u[1:]]); ax.set_ylabel("spin correlation"); ax.set_xlabel("distance between the two sites")
    ax.legend(frameon=False, ncols=3, loc="lower right", fontsize=9); fig.tight_layout(); fig.savefig("report_assets/corr.png"); plt.close(fig)
fig_attempts(); fig_corr()

# ---------------------------------------------------------------- layout helpers
W = A4[0] - 40 * mm
st = lambda n, **k: ParagraphStyle(n, **{**dict(fontName="S", fontSize=10.2, leading=15, textColor=HexColor(INK), spaceAfter=7), **k})
body, small = st("b"), st("s", fontSize=8.8, leading=12.2, textColor=HexColor(INK2), spaceAfter=10)
h1, h2 = st("h1", fontName="SB", fontSize=16, leading=20, spaceBefore=14, spaceAfter=8, keepWithNext=1), st("h2", fontName="SB", fontSize=11.5, leading=15, spaceBefore=8, spaceAfter=3, keepWithNext=1)
cell, cellb = st("c", fontSize=9, leading=12.2, spaceAfter=0), st("cb", fontName="SB", fontSize=9, leading=12.2, spaceAfter=0)
bul = st("bl", leftIndent=12, bulletIndent=2, spaceAfter=4); code = st("cd", fontName="M", fontSize=8.8, leading=12.5, backColor=HexColor("#f4f4f3"), borderPadding=6, spaceBefore=6, spaceAfter=12)
S = []
p = lambda t, s=body: S.append(Paragraph(t, s))
def bl(*t): [S.append(Paragraph(x, bul, bulletText="•")) for x in t]; S.append(Spacer(1, 4))
def tbl(rows, w, num=(), keep=True):
    t = Table([[Paragraph(str(c), ParagraphStyle("x", parent=(cellb if i == 0 else cell), alignment=2 if j in num else 0)) for j, c in enumerate(r)] for i, r in enumerate(rows)], [x * W for x in w], repeatRows=1, hAlign='LEFT')
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 1, HexColor(INK2)), ("LINEBELOW", (0, 1), (-1, -1), .5, HexColor(GRID)), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 5), ("LEFTPADDING", (0, 0), (0, -1), 0)])); S.append(t); S.append(Spacer(1, 10))
def img(f, cap, w=1.0):
    a, b = ImageReader(f).getSize(); S.append(KeepTogether([Image(f, W * w, W * w * b / a), Spacer(1, 3), Paragraph(cap, small)]))
def problem(n, title, what, why, fix): S.append(KeepTogether([Paragraph(f"{n}. {title}", h2), Paragraph(f"<b>What happened.</b> {what}", body), Paragraph(f"<b>Why.</b> {why}", body), Paragraph(f"<b>Fix.</b> {fix}", body)]))
pm = lambda v, e, k=5: f"{v:.{k}f} ± {e:.{k}f}".replace("-", "−")
neg = lambda s: str(s).replace("-", "−")
sci = lambda v: "{}×10<super>−{}</super>".format(*(lambda m, e: (m, int(e)))(*f"{v:.1e}".split("e-")))

# ---------------------------------------------------------------- content
S.append(Paragraph("Teaching a neural network the 4×4 Hubbard model", st("t", fontName="SB", fontSize=23, leading=29, spaceAfter=4)))
p("What was built, what went wrong, and how close it got to the exact answer. Run on an ASUS ProArt P16 (RTX 4070 Laptop GPU), 25–26 December 2026.", st("sub", fontSize=11, leading=15.5, textColor=HexColor(INK2), spaceAfter=14))
p(f"<b>The result.</b> A small neural network ({R['C']['n_params']:,} parameters) learned the lowest-energy quantum state of 16 interacting electrons on a 4×4 grid. Its energy is within "
  f"{100*P['A']['rel']:.3f}%, {100*P['B']['rel']:.3f}% and {100*P['C']['rel']:.3f}% of the exact value at weak, medium and strong interaction. Its wavefunction overlaps the exact one by at least {100*min(P[s]['F'] for s in 'ABC'):.3f}%. "
  f"Final training took {sum(r['dt'] for r in L)/60:.0f} minutes and used {R['C']['peak_vram_gib']:.2f} GiB of GPU memory.")
rows = [["Interaction U/t", "Network energy", "Exact energy", "Relative error", "Overlap with exact"]]
for s in "ABC": q = P[s]; rows.append([f"{q['U']:g}", pm(q["E"], q["err"]), neg(f"{q['exact']:.5f}"), sci(q["rel"]), f"{100*q['F']:.3f}%"])
tbl(rows, (.17, .27, .19, .18, .19), (1, 2, 3, 4))
p("Energies are totals for all 16 sites, in units of the hopping strength t. Each network energy is a separate measurement with 524,288 samples, taken after training with the network frozen.", small)
p("<b>The main lesson.</b> The first version got stuck at an error about 140 times larger than the final one, and showed almost no sign of improving with more training. The starting state mixed several nearly equal-energy spin states. Finding that with exact math, then correcting the start, is what made everything else work.")
p("<b>What did not work.</b> The planned variance extrapolation gave no usable answer. It is explained in section 6.")

p("1. The question", h1)
p("The Hubbard model is one of the simplest descriptions of electrons in a solid that still captures how they avoid each other. It is widely studied in connection with magnetism and high-temperature superconductivity. Electrons live on a grid and two things compete:")
bl("<b>Hopping (t).</b> Electrons lower their energy by moving between neighbouring sites.", "<b>Repulsion (U).</b> Two electrons on the same site cost energy U.")
p("When U/t is small the electrons spread out like waves. When it is large they settle one per site, and neighbouring spins point in opposite directions (antiferromagnetism). Here the grid is 4×4 with edges that wrap around, holding 8 spin-up and 8 spin-down electrons. This is called half filling.")
p("The goal is the ground state, the arrangement with the lowest possible energy. It is hard because quantum mechanics needs a number for every possible arrangement of the electrons, and even this small grid has <b>165,636,900</b> of them. A neural network can stand in for that huge table if it learns to produce the right number for any arrangement it is given.")

p("2. The setup", h1)
tbl([["Item", "What was used"], ["GPU", "NVIDIA RTX 4070 Laptop, 8 GB, driver 592.00"], ["Processor and memory", "AMD Ryzen AI 9 HX 370, 32 GB RAM (16 GB given to Linux)"], ["System", "Windows 11 with Ubuntu under WSL2, Python 3.12 in an isolated environment (nqs_env)"],
     ["Main software", "JAX 0.12.1, NetKet 3.23.0, Flax 0.12.12, Optax 0.2.9"], ["Memory safety", "JAX limited to 80% of GPU memory (6.40 GiB), work split into chunks of 512, 32-bit network weights"]], (.27, .73))

p("3. The exact answer, computed first", h1)
p("To know whether the network is right, the true answer is needed. The full problem was solved on the processor with the Lanczos method, which finds the lowest energy of an enormous matrix without ever storing it.")
rows = [["U/t", "Exact energy", "Per site", "Iterations", "Time", "Leftover error in the solution"]]
for k in ("2", "4", "8"): e = EX[k]; rows.append([k, neg(f"{e['E']:.6f}"), neg(f"{e['E_per_site']:.6f}"), e["iters"], f"{e['seconds']:.0f} s", sci(e["residual_norm"])])
tbl(rows, (.09, .2, .17, .14, .12, .28), (1, 2, 3, 4, 5))
p("A web search did not turn up a published table to compare these with, so they were checked internally: at U/t = 4, NetKet's separately written version of the model was applied to the exact solution and returned the same energy, −13.621854, on all 200 arrangements tested. The exact solutions also showed the ground state is unchanged by every grid symmetry checked and by swapping up and down spins. That fact is used in section 4.")

p("4. How the method works", h1)
bl("<b>The network's job.</b> Given an arrangement of electrons, it outputs one number, the wavefunction. The square of that number is the probability of seeing that arrangement.",
   "<b>Built-in physics.</b> The core is a Slater determinant, a formula that automatically obeys the rule that swapping two identical electrons flips the sign. It starts as the exact answer for U = 0. The network then adjusts it depending on where all the electrons are (backflow) and multiplies in a correction factor (Jastrow).",
   "<b>Symmetry.</b> The output is averaged over all 16 grid shifts and the up/down spin swap, 32 copies in total, because the true ground state has these symmetries.",
   "<b>Sampling.</b> 64 random walkers hop electrons around, visiting arrangements in proportion to their probability. Each training step uses 2,048 samples.",
   "<b>Learning.</b> The energy of any trial wavefunction can never truly be below the ground state energy, so lowering the energy moves towards the right answer. Training uses AdamW first, then MinSR, which accounts for how each weight changes the wavefunction and takes much better steps.",
   "<b>Curriculum.</b> Train at U/t = 2, reuse those weights to start U/t = 4, then reuse those for U/t = 8.")
p("Three numbers show whether to trust a result. <b>Variance</b> is zero for a perfect answer, so smaller is better. <b>R-hat</b> compares the walkers with each other and should be close to 1. <b>Acceptance</b> is the share of proposed moves that are taken.")

p("5. What went wrong, and how it was fixed", h1)
img("report_assets/attempts.png", "Figure 1. Error at U/t = 2 after each change. Attempts 1 to 3 trained for 180 steps, 4 and 5 for 210, and the final run for 900. Attempts 3 to 5 also used longer sampling chains.")
problem(1, "Training got stuck: the starting state was wrong", "The first versions stalled at an error of 5×10<super>−3</super>. Switching to the stronger optimizer barely moved it, although the variance looked healthy.",
  "At half filling, U = 0 does not have one unique answer. Six orbitals share the same energy and only half are filled, so many starting states are equally valid. The one chosen first was a mixture of total spin 0, 1, 2 and 3. The true ground state is purely spin 0. As these states have almost the same energy, the optimizer had little reason to separate them.",
  "Rotating the spins by a specific angle (cosine = 1/√3) removes spin 2, and the up/down symmetry removes spins 1 and 3, leaving pure spin 0. Before any training, overlap with the exact U/t = 2 state rose from 0.415 to 0.856. After the same amount of training, the error fell about 7 times.")
problem(2, "Using all the symmetries was too slow", "Averaging over all 32 symmetry copies took 5.6 seconds per step, about 10 times slower than using the spin swap alone.",
  "The network was run again for every shifted copy of the grid. That was wasted work, because its design guarantees that shifting the input only shifts the output.", "Run the network once and reuse the result for all 16 shifts. Together with a faster determinant routine, this cut the time to about 0.9 seconds per step. With otherwise identical settings, the full symmetry then gave about 10 times lower error than the spin swap alone (5.6×10<super>−5</super> against 5.9×10<super>−4</super>).")
problem(3, "The optimizer was too cautious", "With the corrected state and full symmetry, the error was 1.9×10<super>−4</super> and still falling slowly.", "The MinSR learning rate of 0.03 was too small.",
  "Raising it to 0.1 gave 5.6×10<super>−5</super> in the same number of steps. Adding momentum was also tried at the lower rate (8.9×10<super>−5</super>) and was not needed. Settings were chosen by lowest measured energy, not by comparison with the exact answer.")
problem(4, "R-hat could not pass, even with perfect sampling", "R-hat stayed near 1.03 to 1.07 against a limit of 1.02. Tripling the sampling effort did not change it.",
  "R-hat has a floor that depends on how many samples each walker contributes. A test with perfectly independent random numbers gave 1.030 for 16 samples per walker, so the limit was impossible to meet.", "Fewer walkers with longer chains (64 walkers × 32 samples), which lowers the floor to about 1.016.")
problem(5, "Impossible arrangements produced invalid numbers", "The first test of the network returned “not a number”.", "Some arrangements have a wavefunction of exactly zero, and the code took the logarithm of zero. Training could have hit this too.",
  "A custom determinant routine keeps both the value and its slope finite at zero. A test now covers this case.")
S.append(Paragraph("Smaller problems", h2))
tbl([["Problem", "Cause and fix"], ["Software would not start", "The newest JAX (0.12.2, four days old) broke the newest Flax. Fixed by using JAX 0.12.1."], ["“advance” command missing", "It is not in this NetKet version. The training loop was rewritten, which also allowed bad updates to be rejected before being applied."],
     ["A test asked for 27 GB of GPU memory", "The test evaluated about a million arrangements at once. Fixed by splitting it into chunks. The training itself never ran out of memory."], ["A test wrongly reported failure", "It included arrangements with zero probability, where the energy is undefined. The test was fixed, not the model."],
     ["Electrons froze in the live viewer", "An array was read-only. Fixed by copying it. The training run was not affected."]], (.31, .69), keep=False)

p("6. The final run and its results", h1)
fst = {s: next(r for r in L if r["stage"] == s) for s in "ABC"}
rows = [["Stage", "Steps", "Time", "First energy", "Final energy", "Variance", "R-hat", "Acceptance"]]
for s in "ABC":
    t = [r for r in L if r["stage"] == s]; q = P[s]; rows.append([f"U/t = {q['U']:g}", f"{len(t):,}", f"{sum(r['dt'] for r in t)/60:.0f} min", neg(f"{fst[s]['E']:.2f}"), neg(f"{q['E']:.4f}"), f"{q['var']:.4f}", f"{q['rhat']:.3f}", f"{q['acc']:.2f}"])
tbl(rows, (.13, .1, .11, .14, .15, .12, .1, .15), range(1, 8))
p("Stage 1 used 300 AdamW steps followed by 600 MinSR steps. Stages 2 and 3 used MinSR only (600 and 1,000 steps). Each time U was raised the energy jumped, because the network was still tuned to the previous value, and then recovered within about 50 to 100 steps.")
img("hubbard_4x4_convergence.png", "Figure 2. The full training history. Top: energy per site and variance. Bottom left: error against the exact value, with the final measured error for each stage. Bottom right: the variance extrapolation, which did not work.")
p("The physics is right too, not only the energy", h2)
p("A wavefunction can have a good energy and still get other properties wrong, so two more were compared with the exact solution. The first is how often a site holds two electrons:")
rows = [["U/t", "Network: doubly occupied sites", "Exact"]] + [[f"{P[s]['U']:g}", f"{100*P[s]['docc']:.2f}% ± {100*P[s]['docc_err']:.2f}%", f"{100*P[s]['docc_exact']:.2f}%"] for s in "ABC"]
tbl(rows, (.15, .45, .2), (1, 2))
p("Stronger repulsion pushes electrons apart, as expected. The second is how spins at different distances line up. Positive means they tend to point the same way, negative means opposite ways:")
mx = max(np.abs(np.array(P[s]["corr"]) - P[s]["corr_exact"]).max() for s in "ABC")
img("report_assets/corr.png", f"Figure 3. Spin correlation by distance. Lines are exact and dots are the network. The largest difference at any distance is {mx:.4f}. The alternating sign is antiferromagnetism, and it strengthens as U/t grows.")
p("What did not work, and what needs explaining", h2)
hf = {s: np.mean([r["rhat"] >= 1.02 for r in L if r["stage"] == s and r["kind"] == "sr"]) for s in "ABC"}
bl("<b>Variance extrapolation is inconclusive.</b> The idea is to plot energy against variance during late training and read off the energy at zero variance. By then the variance hardly changed, so there was no trend to follow (correlations of 0.25, −0.20 and 0.08), and the answer moved when the fitting window changed. No extrapolated energy is claimed. A proper version would compare networks of clearly different quality.",
   f"<b>Acceptance at U/t = 8 stayed low.</b> It fell below 0.20, the level at which extra moves were to be added, so at step 9 the run added moves that swap the contents of neighbouring sites. That raised acceptance from {P['C']['acc_hop_only']:.2f} to {P['C']['acc']:.2f}. It stayed low even with the extra moves, which is natural at strong repulsion, since most hops would create a costly double occupancy. The final R-hat of {P['C']['rhat']:.3f} shows the sampling was still sound.",
   f"<b>R-hat was not under 1.02 at every single step.</b> It was above the limit in {100*hf['A']:.0f}%, {100*hf['B']:.0f}% and {100*hf['C']:.0f}% of MinSR steps in the three stages, mostly noise around the 1.016 floor. All final measurements are near 1.001.",
   f"<b>The first U/t = 2 measurement was off.</b> The automatic check after training gave {neg(f'{R['A']['E']:.5f}')} ± {R['A']['err']:.5f}, higher than its own overlap and variance should allow. All three stages were measured again with 8 times more samples and a new random seed. Those are the numbers in this report. The original errors were {sci(R['A']['rel'])}, {sci(R['B']['rel'])} and {sci(R['C']['rel'])}.")

p("7. How the results were checked", h1)
tbl([["Check", "Outcome"], ["With U = 0, every tested arrangement must give an energy of exactly −24", "Passed: −24.00000000 for all versions"], ["NetKet's model applied to the exact solution", "Passed: matches the exact energy at U/t = 4"], ["Wavefunction unchanged by grid shifts and spin swap", "Passed"],
     ["Slopes used for learning, compared with a direct numerical estimate", "Passed: differ by 3×10<super>−6</super> at most"], ["Walkers reproduce a distribution with a known answer", "Passed, with both move types"], ["Overlap with the exact wavefunction", f"{100*P['A']['F']:.3f}%, {100*P['B']['F']:.3f}%, {100*P['C']['F']:.3f}%"],
     ["Recovery from running out of memory", "Passed using a simulated failure. It never happened in the real run."]], (.6, .4))

p("8. What this does and does not show", h1)
bl("<b>It is a test case, not a new discovery.</b> At this size the exact method is actually faster, about 10 minutes for all three energies. The value is in showing the network method works where it can be checked. The exact method becomes impossible on larger grids, while this one can still run.",
   "<b>Only one run was made.</b> The final training used one random seed, so the spread between repeated runs is unknown.",
   "<b>The benefit of the curriculum was not measured.</b> Training U/t = 8 directly from scratch was not tried for comparison.",
   "<b>Half filling is the easier case.</b> Removing electrons, which is the regime of interest for superconductivity, is harder. These accuracies should not be assumed to carry over.",
   "<b>There is room to improve.</b> Under 10% of the allowed GPU memory was used, so a larger network or more samples would fit.")

p("9. Files and how to run it again", h1)
tbl([["File", "Purpose"], ["setup_check.py", "Confirms the GPU and memory limit"], ["exact_diag.py, exact_energies.json", "Exact solution and its energies"], ["model.py", "The network, starting state and sampling moves"], ["train_curriculum.py", "The three-stage training, with automatic resume"],
     ["analyze.py, precise_eval.py, precise.json", "Final measurements and Figure 2"], ["shell_analysis.py", "The spin analysis that explained the stall"], ["viewer.py, viewer.html", "Live browser viewer"], ["test_model.py, test_recovery.py", "The checks in section 7"], ["runs/main", "Training log and saved networks"]], (.42, .58))
p("From the session folder in PowerShell. Use a new output name, because the finished run in runs/main would otherwise be detected as complete:")
S.append(Paragraph("wsl -d Ubuntu -- bash ./w.sh python train_curriculum.py --out runs/new", code))
a, b = ImageReader("report_assets/viewer.jpg").getSize()
img("report_assets/viewer.jpg", "Figure 4. The live viewer after training finished. Its electrons come from a small separate simulation on the processor, using the latest saved network. Its acceptance of 0.10 is for simple hops only.", .45)

def deco(c, d):
    c.saveState(); c.setFont("S", 8.5); c.setFillColor(HexColor(INK2)); c.drawString(20 * mm, 11 * mm, "4×4 Hubbard model with a neural quantum state"); c.drawRightString(A4[0] - 20 * mm, 11 * mm, str(d.page)); c.restoreState()
doc = BaseDocTemplate("Hubbard_NQS_Report.pdf", pagesize=A4, title="Teaching a neural network the 4×4 Hubbard model", author="", subject="Neural quantum state simulation report")
doc.addPageTemplates(PageTemplate("p", [Frame(20 * mm, 18 * mm, W, A4[1] - 36 * mm, 0, 0, 0, 0)], onPage=deco)); doc.build(S)
import pymupdf
D = pymupdf.open("Hubbard_NQS_Report.pdf"); os.makedirs("report_assets/pages", exist_ok=True)
for i, g in enumerate(D): g.get_pixmap(dpi=70).save(f"report_assets/pages/{i+1:02d}.png")
txt = "".join(g.get_text() for g in D); face = fm.get_font(F + "segoeui.ttf"); cm = face.get_charmap(); print(len(D), "pages; missing glyphs:", {c for c in txt if ord(c) > 32 and ord(c) not in cm})
from PIL import Image as I
ims = [I.open(f"report_assets/pages/{i+1:02d}.png") for i in range(len(D))]; w, h = ims[0].size
for k in range(0, len(ims), 4):
    s = I.new("RGB", (w * min(4, len(ims)) // 2, h * 2), "#999"); [s.paste(m, ((j % 2) * w, (j // 2) * h)) for j, m in enumerate(ims[k:k + 4])]; s.save(f"report_assets/pages/sheet{k//4+1}.png")
