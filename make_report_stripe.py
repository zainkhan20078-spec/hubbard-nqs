"""Builds report_stripe.pdf and stripe_profiles.png from the measured files (no jax, no GPU).

    MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash -c "~/report_env/bin/python make_report_stripe.py"

Pairing results that are not on disk yet are shown as PENDING boxes; run it again later to fill them in."""
from stripe_lib import *
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, CondPageBreak
for n_, f_ in (("S", "segoeui"), ("SB", "segoeuib"), ("SI", "segoeuii"), ("M", "consola")): pdfmetrics.registerFont(TTFont(n_, F + f_ + ".ttf"))
pdfmetrics.registerFontFamily("S", normal="S", bold="SB", italic="SI", boldItalic="SB")
profiles(); fig_heat(); fig_train(); fig_exact(); PAIRS = fig_pairs()

# ---------------------------------------------------------------- formatting and layout
neg = lambda s: str(s).replace("-", "−")
nz = lambda v, d: 0.0 if round(v, d) == 0 else v          # no "minus zero"
fx = lambda v, d=4: neg(f"{nz(v, d):.{d}f}")
par = lambda v, e, d: neg(f"{nz(v, d):.{d}f}({max(1, round(abs(e) * 10 ** d))})")
site = lambda r, d=6, n=N: par(r["E"] / n, r["err"] / n, d)
W = A4[0] - 40 * mm
st = lambda n, **k: ParagraphStyle(n, **{**dict(fontName="S", fontSize=10, leading=14.4, textColor=HexColor(INK), spaceAfter=6.5), **k})
body, small = st("b"), st("s", fontSize=8.5, leading=11.6, textColor=HexColor(INK2), spaceAfter=10)
h0 = st("h0", fontName="SB", fontSize=22, leading=28, spaceAfter=4)
h1 = st("h1", fontName="SB", fontSize=15.5, leading=20, spaceBefore=11, spaceAfter=7, keepWithNext=1)
h2 = st("h2", fontName="SB", fontSize=11.3, leading=15, spaceBefore=6, spaceAfter=4, keepWithNext=1)
cell, cellb = st("c", fontSize=8.6, leading=11.3, spaceAfter=0), st("cb", fontName="SB", fontSize=8.6, leading=11.3, spaceAfter=0)
bul = st("bl", leftIndent=12, bulletIndent=2, spaceAfter=3.5); code = st("cd", fontName="M", fontSize=7.6, leading=11.2, leftIndent=6, backColor=HexColor("#f4f4f3"), borderPadding=6, spaceBefore=6, spaceAfter=12)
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
    g = [t] + ([Spacer(1, 4), Paragraph(cap, small)] if cap else [Spacer(1, 10)]); S.append(KeepTogether(g)) if keep else S.extend(g)
figno = [0]
def img(f, cap, w=1.0):
    figno[0] += 1; a, b = ImageReader(f).getSize(); S.append(KeepTogether([Image(f, W * w, W * w * b / a), Spacer(1, 3), Paragraph(f"Figure {figno[0]}. {cap}", small)]))
PENDING = []
def pend(what):
    PENDING.append(what); t = Table([[Paragraph(f"<b>PENDING: measurement still running.</b> {what}", cell)]], [W], hAlign="LEFT")
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1.2, HexColor("#fbb315")), ("BACKGROUND", (0, 0), (-1, -1), HexColor("#fff6df")), ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 9)])); S.extend([t, Spacer(1, 10)])
e3 = lambda v, e, d=2: par(v * 1e3, e * 1e3, d)
ends = lambda k: (R8[k]["stag_col"][0][7], R8[k]["stag_col_err"][0][7])
KS = ("ky2", "walls1", "ky0", "pbc"); rt = {k: ratio(k) for k in KS}; PM, PE = pin_profile(); PF = free_pin(); TD, TF = by_distance(np.array(R8["pbc"]["stag_col"]), True) * 1e3, by_distance(FR[True]["stag"], True) * 1e3
gap = (R8["ky0"]["E"] - R8["ky2"]["E"]) / N; gap2 = (R8["ky0"]["E"] - R8["walls1"]["E"]) / N; X8 = EV["ky2"]["extrap"]["8"]
ENUM = J('runs/enum_pairs_4x4.json'); PT = J("pair_text.json") or {}          # wording written by hand after the pairing numbers were read; empty until then

# ================================================================ 1
p("Stripes and pairing in the Hubbard model", h0)
p("A neural network wavefunction for 8×4 sites at 1/8 hole doping and U/t = 8, run on one laptop graphics card. Work done from 27 to 29 December 2026.", small)
H("1. What came out")
bl(f"<b>One antiphase wall on the open cylinder.</b> In the lowest state found, the spin pattern on the left half is reversed on the right half. The staggered spin correlation between the two ends is {e3(*ends('ky2'))}×10<super>−3</super>; electrons without interaction give 0. The holes sit where the flip happens. A second run from a different start gives the same picture.",
   f"<b>An edge field shows the flip directly.</b> With a small field on the first column only, the staggered spin goes smoothly from {fx(PM[0], 3)} to {fx(PM[7], 3)} and changes sign between columns 4 and 5.",
   f"<b>The torus surprised me.</b> I expected no wall there, because one wall cannot close on a ring of 8 columns. Yet the spin correlation also turns negative half way round ({fx(TD[4, 0], 1)}×10<super>−3</super>), and the spin peak sits at (3π/4, π), {100 * (rt['pbc'][0] - 1):.0f}% above (π, π). That fits two walls. No matching charge peak was found.",
   "<b>This is a sign of stripes, not proof of stripe order.</b> Eight columns hold one stripe period, so the lattice cannot show that the pattern repeats.",
   PT.get("summary", "<b>Pairing: still being measured.</b> The first, small measurement was not reproducible between runs, so it is not used."),
   f"<b>The accuracy goal was missed.</b> The goal was a variance per site below 0.015 at U/t = 8. The four runs without a field reached {min(R8[k]['var'] for k in KS) / N:.3f} to {max(R8[k]['var'] for k in KS) / N:.3f}. The 16×4 lattice was not run, because it was too slow on this machine.")
tbl([["State (U/t = 8)", "Energy per site (t)", "Variance per site", "Double occupancy", "S²", "End-to-end spin (10<super>−3</super>)", "S(3π/4,π) / S(π,π)"]] +
    [[LAB[k], site(R8[k]), par(R8[k]["var"] / N, R8[k]["var_err"] / N, 3), par(R8[k]["docc"], R8[k]["docc_err"], 5), par(R8[k]["S2"], R8[k]["S2_err"], 3), e3(*ends(k), 1) if k != "pbc" else "no ends", par(*rt[k], 3)] for k in KS],
    (.23, .15, .13, .13, .1, .14, .12), (1, 2, 3, 4, 5, 6), cap="262,144 samples each. The digits in brackets are the statistical error of the last digits. ky is the momentum around the cylinder. Torus and cylinder energies cannot be compared directly, because the torus has 64 bonds and the cylinder 60.")
img("stripe_profiles.png", "The main results at a glance. The dotted line in panel 1 is the average of 1/8.")

# ================================================================ 2
H("2. What was asked, and what this lattice can show")
p("The Hubbard model lets electrons hop between neighbouring sites (strength t = 1) and charges an energy U when two share a site. With one electron in eight removed, published work finds stripes at U/t = 8: lines rich in holes, with the up-down spin pattern reversed from one side of a line to the other. The best-known pattern has a charge period of 8 columns and a spin period of 16 [1].")
bl("<b>8×4 with 4 holes holds exactly one such stripe.</b> On the open cylinder it fits. On the torus a single wall is impossible, because the spin pattern must match itself after 8 columns. Two walls are possible, with spin period 8 and charge period 4.",
   "<b>The spin on a site is exactly zero on average.</b> The states have total spin zero, so walls cannot be read from single sites. They are read from correlations between columns, or from a separate run with an edge field.",
   "<b>Eight columns are too few to tell slow from fast pairing decay.</b> Any pairing result here is about short distances only.")
p("“Staggered” means that the spin is multiplied by +1 and −1 like the squares of a chessboard. A perfect up-down pattern then has the same sign everywhere, and a wall shows up as a change of sign.")
h("2.1 Choice of starting states")
p("At U = 0 the last electrons can go into several levels of equal energy. The script shell_analysis_8x4.py works out which combination wins when a small U is switched on. On the cylinder it is a spin singlet with ky = π. On the torus it is a singlet with zero momentum. The cylinder was also run at ky = 0 as a comparison.")

# ================================================================ 3
H("3. The wavefunction and its training")
npar = R8["ky2"]["n_params"]
bl("<b>Eight determinants with backflow.</b> Every orbital depends on where all other electrons are. The dependence comes from a convolutional network with 3 residual blocks and 48 channels, plus a Jastrow factor.",
   f"<b>General determinants.</b> Up and down electrons share one 28×28 matrix instead of two 14×14 ones. This gives {npar:,} parameters, above the 100,000 to 150,000 asked for. On 4×4 it cut the error by more than half.",
   "<b>Symmetry.</b> The result is averaged over the 4 shifts around the cylinder and the exchange of up and down spins. Shifts along x are not built in.",
   "<b>Training.</b> 300 AdamW steps, then MinSR (a natural-gradient method) with 2,048 samples from 64 walkers per step and a penalty of 0.1 S² for wrong total spin.")
p("The settings in the request (small steps, strong damping) reached only 0.8% error on the exactly solvable 4×4 lattice, and more steps did not help. Tests that changed one setting at a time led to a larger step (0.1), weaker damping (0.001) and a looser step limit (10).")
img(AS + "train.png", "Left: energy during training on the cylinder, averages over 25 steps. Both ky = π runs meet although they start differently. Right: variance per site, medians over 25 steps; medians hide rare large values, so the final measured variances are higher. The torus energy is left out of the first panel because its scale differs.")

# ================================================================ 4
H("4. Checks against exact 4×4 results")
ex, nw = ED["cyl_U8"], V4["new"][8]; hx = 1 - np.array(ex["n"]).reshape(4, 4).mean(1); rel = lambda r, e: f"{100 * (r['E'] - e) / abs(e):.2f}%"
p("A 4×4 cylinder with the same doping (7 up, 7 down) can be solved exactly. The production settings were tested there first.")
tbl([["4×4 cylinder", "Network", "Exact"], ["Energy per site, U/t = 8", site(nw, 6, 16), fx(ex["e"], 6)], ["Relative error", rel(nw, ex["E"]), "0"], ["Variance per site", fx(nw["var"] / 16), "0"], ["Double occupancy", fx(nw["docc"], 5), fx(ex["D"], 5)],
     ["Holes per site, columns 1 to 4", ", ".join(fx(v) for v in nw["hole_x"]), ", ".join(fx(v) for v in hx)]], (.36, .32, .32), (1, 2), cap=f"The earlier settings gave an error of {rel(V4['old_ky2'][8], ex['E'])} at U/t = 8 in the correct sector.")
p("On 4×4 the correct sector changes with U: ky = 0 at U/t = 2 and 4, ky = π at U/t = 8. That is why both were run on 8×4. No exact result exists for the open 8×4 cylinder, so there the only checks are the variance, the agreement between runs and the U = 0 limit.")
img(AS + "exact.png", "4×4 cylinder at U/t = 8. Left: holes per column. Right: pair correlations, black bars are exact.")

# ================================================================ 5
H("5. The cylinder")
h("5.1 Energies")
u = FIN["ky2"]; x2, x4 = EV["ky2"]["extrap"]["2"], EV["ky2"]["extrap"]["4"]
tbl([["Cylinder, ky = π", "Energy per site", "Variance per site", "End-to-end spin (10<super>−3</super>)", "Extrapolated energy"]] + [[f"U/t = {U}", site(u[U]), fx(u[U]["var"] / N), e3(u[U]["stag_col"][0][7], u[U]["stag_col_err"][0][7], 1), par(x["E0"] / N, x["err"] / N, d) + f", χ²/dof {x['chi2_dof']:.1f}"] for U, x, d in ((2, x2, 6), (4, x4, 4), (8, X8, 4))],
    (.2, .2, .17, .2, .23), (1, 2, 3, 4), cap="Extrapolation: a straight line of energy against variance through snapshots taken during training, to zero variance. χ²/dof above about 1 means that the points do not lie on a line within their errors. The errors are widened for that, but the values at U/t = 4 and 8 stay rough.")
p(f"The end-to-end spin correlation is negative at all three strengths and grows with U. At U = 0 it is zero, so the flip comes from the interaction.")
p(f"<b>ky = π wins.</b> The ky = 0 state lies {fx(gap2, 4)} to {fx(gap, 4)} t per site higher, about {gap * N:.2f} t in total. The run with the stripe start used the same training schedule as ky = 0 and still shows the gap, so the schedule does not cause it. The two ky = π runs differ by only {par((R8['walls1']['E'] - R8['ky2']['E']) / N, np.hypot(R8['walls1']['err'], R8['ky2']['err']) / N, 5)}.")
h("5.2 Holes and spins")
tbl([["Holes per site in column"] + [str(i) for i in range(1, 9)]] + [[LAB[k]] + [fx(v, 3) for v in R8[k]["hole_x"]] for k in KS] + [["cylinder, U = 0 (exact)"] + [fx(v, 3) for v in FR[False]["holes"]]], (.36,) + (.08,) * 8, tuple(range(1, 9)),
    cap="Statistical errors are at most 0.001. The cylinder is mirror symmetric, but the measured left and right halves differ by up to 0.009. A realistic uncertainty is therefore about 0.005 per column.")
p("Open ends push holes to the middle even without interaction, as the last row shows. The hole band alone is therefore weak evidence. What counts is that the spin pattern flips exactly across that band, and that the ky = 0 state has a similar hole band but no flip.")
img(AS + "heat.png", "Staggered spin correlation between columns (10⁻³). Blue: same pattern. Red: reversed pattern. In the ky = π cylinder the two ends are opposite. In the ky = 0 cylinder they are not. On the torus the columns half way round are opposite.")
h("5.3 With a field on one edge")
Ef = -.25 * 4 * PM[0]
p(f"A staggered field of 0.25 was applied to column 1 only, starting from the ky = π state. The last column feels no field, yet its staggered spin is {par(PM[7], PE[7], 3)}, opposite to {par(PM[0], PE[0], 3)} at the field edge.")
tbl([["Staggered spin in column"] + [str(i) for i in range(1, 9)], ["U/t = 8"] + [fx(v, 3) for v in PM], ["U = 0, same field (exact)"] + [fx(v, 3) for v in PF]], (.36,) + (.08,) * 8, tuple(range(1, 9)), cap=f"The largest possible value is 0.5. The energy per site is {site(R8['pin'])}, including {fx(Ef / N, 5)} from the field itself.")
p("Without interaction the same field gives small values that alternate from column to column and no smooth wall. Only one field strength was run, and the energy was still falling slowly at the end. The sizes are therefore not zero-field values; only the change of sign is a safe result.")

# ================================================================ 6
H("6. The torus")
p(f"The energy per site is {site(R8['pbc'])}. The holes are spread evenly, between {fx(min(R8['pbc']['hole_x']))} and {fx(max(R8['pbc']['hole_x']))} per site. An exact state would be perfectly flat, so the leftover differences measure the error of the network.")
tbl([["Staggered spin correlation (10<super>−3</super>) at column distance", "0", "1", "2", "3", "4"], ["torus, U/t = 8"] + [fx(v, 1) for v in TD[:, 0]], ["spread between starting columns"] + [fx(v, 1) for v in TD[:, 1]], ["torus, U = 0 (exact)"] + [fx(v, 1) for v in TF[:, 0]]], (.5,) + (.1,) * 5, (1, 2, 3, 4, 5))
p("Distance 4 is the far side of the ring, and there the pattern is reversed. In momentum space this is a peak at (3π/4, π), a spin period of 8 columns. The same lattice without interaction peaks at (π, π), so the shift is not just an effect of the filling.")
bl("<b>What fits:</b> two walls that move freely round the ring. They would leave the hole density flat, as seen.",
   f"<b>What is missing:</b> such walls should also give a charge peak at (π/2, 0). N(q) rises smoothly there ({fx(q_line('pbc', 'Nq', 0)[0][2], 3)} at π/2, {fx(q_line('pbc', 'Nq', 0)[0][3], 3)} at 3π/4, {fx(q_line('pbc', 'Nq', 0)[0][4], 3)} at π). The charge side of the pattern is not confirmed.",
   "<b>What was not tested:</b> only the zero-momentum state was run on the torus. The comparison with the ky = π cylinder changes the boundary and the momentum at the same time.",
   "<b>One run only:</b> the torus result comes from a single training run and one starting point.")

# ================================================================ 7
H("7. Pairing")
p("Superconductivity would show up as pairs of electrons that stay linked over long distances. The quantity measured is how strongly removing a singlet pair on one bond is connected with adding one on another bond. The part that independent electrons would give anyway is subtracted (“connected”). In a d-wave pattern, vertical with vertical bonds is positive, and vertical with horizontal bonds is negative.")
h("7.1 Is the pairing code right?")
p("The first pairing numbers came from only 4,096 configurations per state and disagreed between runs, although the runs describe nearly the same state. The code had also never been compared with a known answer. So exact values were computed for the 4×4 cylinder with separate code, and every state was measured again with many more configurations.")
p("<b>The check found a bug.</b> When one electron moved, the code also put an electron of the other spin on the first site. This spoiled the part that is subtracted for independent electrons, in about half of the configurations. The full pair values were right, and energies, holes and spins do not use this code. After the fix, a 3×4 lattice was summed over all 48,400 configurations, so without sampling noise. The code then agreed with the exact values to better than 10<super>−7</super>. Every connected value measured before the fix was discarded.")
if MORE4 and MORE4.get('kin_from_G'):
    rows = [["4×4 cylinder, connected (10<super>−3</super>)", "Distance", "Network, sampled", "Network, no sampling", "Exact"]]
    for kd, nm in (("vv", "vertical, vertical"), ("vh", "vertical, horizontal")):
        for r_, v, e in pair_pts(MORE4, kd):
            k = f"{kd}_{r_:g}"
            if k in XP: c = XP[k]["conn"] * 1e3; rows.append([nm, f"{r_:g}", par(v, e, 2), fx(ENUM["net"]["pairs"][k]["conn"] * 1e3, 2), fx(c, 2)])
    tbl(rows, (.36, .12, .18, .2, .14), (1, 2, 3, 4), cap=f"Sampled: {MORE4['pair_samples']:,} configurations. No sampling: the network evaluated on all 130.9 million configurations.")
    p(f"As a second check, the kinetic energy computed from the same one-electron matrix is {fx(MORE4['kin_from_G'], 2)}, against {fx(MORE4['kin_measured'], 2)} measured directly.")
    nv, xv = (ENUM[a]["pairs"]["vv_1"]["conn"] for a in ("net", "exact")); nh, xh = (ENUM[a]["pairs"]["vh_1.5"]["conn"] for a in ("net", "exact"))
    p(f"<b>The sampling is right, the state is not perfect.</b> The sampled values agree with the network’s own values within their errors. But the network’s own value differs from the exact one: it is {100 * (1 - nv / xv):.0f}% too small for neighbouring vertical bonds and {100 * (nh / xh - 1):.0f}% too large for vertical with horizontal bonds. This happens although the state overlaps {100 * ENUM['overlap2']:.2f}% with the exact one and its energy is only 0.12% off.")
    p("<b>What this means for 8×4:</b> pairing is a tiny quantity that a good energy does not guarantee. The 8×4 states are less accurate, so their pair values carry an unknown error, probably at least this large, on top of the error bars shown. More samples cannot remove it.")
else: pend("The 4×4 comparison is filled in when it finishes.")
h("7.2 The 8×4 states")
if PAIRS:
    p("Each state was measured on 20,480 to 24,576 configurations, collected in five or six separate rounds. The one-electron matrix that is needed for the subtraction was measured in the first round of each state, on 4,096 configurations. Its uncertainty is included in the error bars.")
    img(AS + "pairs.png", "Connected pair correlations on 8×4. Markers are shifted slightly sideways to keep them apart.")
    ks = [k for k in KS if MORE[k]]; ds = [r_ for r_, *_ in pair_pts(MORE[ks[0]], "vv")]
    for kd, nm in (("vv", "Vertical with vertical bonds"), ("vh", "Vertical with horizontal bonds")):
        P = {k: {round(a, 1): (b, c) for a, b, c in pair_pts(MORE[k], kd)} for k in ks}; ds = sorted(set().union(*P.values()))
        tbl([[f"{nm} (10<super>−3</super>)"] + [f"{d:g}" for d in ds]] + [[LAB[k]] + [par(*P[k][d], 2) if d in P[k] else "–" for d in ds] for k in ks], (.23,) + (.77 / len(ds),) * len(ds), tuple(range(1, len(ds) + 1)), pad=2.4, cap="Columns: distance in lattice columns. " + "; ".join(f"{LAB[k]}: {MORE[k]['pair_samples']:,} configurations" for k in ks) + "." if kd == "vh" else None)
    SG = J("runs/pair_signal.json")
    if SG:
        sg = {k: SG[RUN[k]] for k in ks}; f3 = lambda k, a, i: par(sg[k][a][i] * 1e3, sg[k][a + "_err"][i] * 1e3, 2)
        tbl([["Average over distances (10<super>−3</super>)", "d-wave, 2 and more", "d-wave, 4 and more", "s-wave, 2 and more", "Kinetic energy: matrix", "Kinetic energy: direct"]] + [[LAB[k], f3(k, "d", 0), f3(k, "d", 2) if k != "pbc" else "–", f3(k, "s", 0), par(sg[k]["kin"], sg[k]["kin_err"], 2), fx(sg[k]["kin_measured"], 2)] for k in ks], (.25, .15, .15, .15, .15, .15), (1, 2, 3, 4, 5),
            cap="d-wave: vertical-vertical minus vertical-horizontal, averaged over all distances from 2 (or 4) columns on. s-wave: the same with a plus sign. Each average is one number with its own error, because values at different distances are not independent. On the torus only one distance is 4 or more, so no value is given.")
    for t in PT.get("result", []): p(t)
else: pend("The 8×4 pairing measurement (5 hours, shared by the four states) is filled in when it finishes.")

# ================================================================ 8
H("8. Compared with published work")
bl(f"<b>Energy.</b> For the infinite lattice, several methods agree on −0.767 ± 0.004 t per site [1]. The torus gives {site(R8['pbc'], 4)} and the cylinder {site(R8['ky2'], 4)}, or about {par(X8['E0'] / N, X8['err'] / N, 4)} after extrapolation. These are not like for like: a small lattice and missing edge bonds shift the energy. The comparison only shows that the values are reasonable.",
   "<b>Stripe pattern.</b> The published ground state is a vertical stripe with charge period 8 and the spin pattern reversed across it. Periods 5 to 8 are nearly equal in energy, and period 4 is clearly higher [1]. One wall on the 8-column cylinder agrees with this. The torus forces the shorter spin period of 8.",
   f"<b>Pairing.</b> Large calculations with widths up to 8 find that pair correlations fall off exponentially, over about {LIT['qin_xi']} columns on a width-6 cylinder with filled stripes, and no superconductivity in this model [2]. " + PT.get("lit", "An 8-column lattice cannot test that."))
p("I looked for a published energy of an open 8×4 cylinder and found none. A width-4 value quoted elsewhere could not be traced to a printed table, so it is not used here.")

# ================================================================ 9
H("9. What went wrong")
p("The main problems, what each one did, and what was done about it.")
g = PREC["GPU32 batch 512"]
tbl([["Problem", "What it did", "What was done"],
     ["Requested optimiser settings too cautious", "0.8% error on 4×4, stuck", "One-change-at-a-time tests, new settings, 0.12% error"],
     ["Broken gradients on 8×4", "Training stopped within 5 steps. Some starting determinants are exactly zero, and value and gradient were computed in two inconsistent ways", "Both now come from one factorisation. In about 0.25% of random starting matrices the gradient is still too small; this affects only the start"],
     ["Graphics driver resets", "Three in the tests, five in the ky = 0 run, eight in the stripe-start run, two on the torus", "Automatic restart from the last save (every 20 steps). An active overclock (+50 MHz core, +200 MHz memory) is the likely cause but not proven"],
     ["Laptop shut down on 28 December, 19:53", "About 8 training steps lost", "Restarted from step 420 of 600"],
     ["Heat", "82 W average, 70 °C", "On request, the graphics card now works in small pieces with rests: 43 W on average in training, about 2.7 times slower, same numbers. The temperature fell to 58 °C at first but was back at 66 to 71 °C during the torus measurement"],
     ["First pairing result not reproducible", "Runs of nearly the same state disagreed", "Discarded and measured again (section 7)"],
     ["Bug in the pairing code", "The subtracted part was wrong in every run. A first comparison with exact values missed it, because its error bars were too large", "Found with more data, fixed, and tested without sampling noise (section 7.1)"],
     ["Wrong expectation for the torus", "Planned as a control without walls", "Reported as found (section 6)"]], (.24, .38, .38), keep=False, pad=2)
p(f"<b>Rounding.</b> The network runs in 32-bit arithmetic. Changing an internal batch size changed single energies slightly, so {PREC['n']} configurations were recomputed in 64-bit. Single energies are off by {g['median']:.3f} t (median), but the errors cancel: the average shifts by {neg(f'{g['mean'] * 1e6:.0f}')}×10<super>−6</super> t per site, far below the statistical error of {R8['pbc']['err'] / N * 1e6:.0f}×10<super>−6</super>.")

# ================================================================ 10
H("10. Departures from the request")
bl("Learning rate, damping and step limit differ from the request (section 3).", f"{npar:,} parameters instead of 100,000 to 150,000.",
   "The path U/t = 2, 4, 8 was used for one run only, with 150 steps at U/t = 2 and 4. The others started at U/t = 8, because the path gave no gain on 4×4.",
   "The variance goal of 0.015 was reached at U/t = 2 on 8×4 and at U/t = 8 on 4×4, but not at U/t = 8 on 8×4.",
   "The 16×4 cylinder was timed (57 s per step at full speed, before the general determinant roughly doubles that) but not run.",
   "Energy extrapolation was done for one run only. The others have no measured snapshots.",
   "The cylinder run was split into four: two momenta, a stripe start and an edge field.")
H("11. Limits")
bl("<b>Size.</b> One stripe period fits. Repetition, stripe order in a large system and long-range pairing are out of reach.",
   "<b>Variational error.</b> All energies are upper bounds within statistical error. On 8×4 the variance is 4 to 7 times larger than on the checked 4×4 lattice, so the energy error is probably larger than 0.12%. It is not known exactly.",
   "<b>Heavy tails.</b> A few configurations dominate the variance. " + f"Leaving out the largest 0.1% lowers it from {fx(R8['ky2']['var'] / N, 3)} to {fx(R8['ky2']['var_trim'] / N, 3)} in the main run.",
   "<b>Few repeats.</b> The ky = π cylinder has two independent starts. The ky = 0 cylinder, the torus and the field run have one each.",
   "<b>Error bars are statistical only.</b> The left-right difference in the hole profile shows that the real uncertainty can be several times larger.")

# ================================================================ 12
H("12. Run times, files and how to repeat it", 90)
hrs = {k: sum(x["dt"] for x in LOG[k]) / 3600 for k in RUN}; med = lambda k: np.median([x["dt"] for x in LOG[k] if x["stage"] == "C" and x["kind"] == "sr"])
tbl([["Run", "Training steps", "Training hours", "Median s per step", "Peak GPU memory (GiB)", "Driver resets"]] + [[LAB[k], f"{len(LOG[k]):,}", f"{hrs[k]:.1f}", f"{med(k):.0f}", f"{max(x['vram'] for x in LOG[k]):.1f}", str(sum("=== driver error" in l for l in open(RUN[k] + ".log", errors="replace")))] for k in RUN],
    (.3, .14, .14, .15, .15, .12), (1, 2, 3, 4, 5), cap=f"Sum of the step times: {sum(hrs.values()):.1f} hours. Restarts and measurements come on top. The torus ran its last 180 steps in the slower low-power mode.")
tbl([["File", "Contents"], ["shell_analysis_8x4.py", "Starting states"], ["model_stripe.py, train_stripe.py", "Network, energy, training"], ["eval_stripe.py, pair_stripe.py, pair_signal.py", "Frozen measurements, long pairing measurement, overall pairing signal"], ["gentle.py", "Work in small pieces with rests"],
     ["exact_4x4_doped.py, exact_pairs.py", "Exact 4×4 results"], ["free_control.py, torus_control.py, precision_stripe.py", "Controls and precision check"], ["test_mover.py, enum_4x4.py, enum_pairs.py", "Pairing tests without sampling noise"], ["stripe_lib.py, make_report_stripe.py", "Charts and this report"], ["notes_stripe.md", "Lab notes with times"], ["runs/stripe_8x4_…", "One folder per run: settings, log, weights, results"]], (.46, .54), pad=1.6)
S.append(KeepTogether([Paragraph("<br/>".join(["# torus, gentle mode (PowerShell, from the project folder)", "wsl -d Ubuntu -- env GENTLE=1.5 bash ./w.sh python train_stripe.py --out runs/new_torus --pbc `", "&#160;&#160;--Us 8 --stages C --adam 300 --sr 600 --gen --diag_shift 1e-3 --lr_sr 0.1 --clip 10",
    "# measurement", "wsl -d Ubuntu -- env GENTLE=1.5 bash ./w.sh python eval_stripe.py --run runs/new_torus --no_snaps"]), code)]))
H("Sources", 40)
tbl([["#", "Source"], ["1", "Zheng et al., Stripe order in the underdoped region of the two-dimensional Hubbard model, Science 358, 1155 (2017), arXiv:1701.00054"], ["2", "Qin et al., Absence of superconductivity in the pure two-dimensional Hubbard model, Phys. Rev. X 10, 031016 (2020), arXiv:1910.08931"]], (.05, .95), pad=2)


def deco(cv, d): cv.saveState(); cv.setFont("S", 8.5); cv.setFillColor(HexColor(INK2)); cv.drawString(20 * mm, 11 * mm, "Stripes and pairing in the Hubbard model"); cv.drawRightString(A4[0] - 20 * mm, 11 * mm, str(d.page)); cv.restoreState()
OUT = "report_stripe.pdf"; doc = BaseDocTemplate(OUT, pagesize=A4, title="Stripes and pairing in the Hubbard model", author="", subject="Neural quantum state simulation report")
doc.addPageTemplates(PageTemplate("p", [Frame(20 * mm, 18 * mm, W, A4[1] - 34 * mm, 0, 0, 0, 0)], onPage=deco)); doc.build(S)
import pymupdf
D = pymupdf.open(OUT); txt = "".join(g_.get_text() for g_ in D); cm = fm.get_font(F + "segoeui.ttf").get_charmap(); os.makedirs(AS + "pages", exist_ok=True)
for i, g_ in enumerate(D): g_.get_pixmap(dpi=70).save(f"{AS}pages/p{i + 1:02d}.png")
print(len(D), "pages; missing glyphs:", sorted({c for c in txt if ord(c) > 32 and ord(c) not in cm}), "; PENDING:", PENDING or "none")
