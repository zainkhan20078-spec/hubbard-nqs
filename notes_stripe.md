# Phase 3 working notes (stripes and pairing, 1/8 doping, U/t = 8)

## Spec problems found before training
- <Sz(x,y)> = 0 exactly in a singlet (and by the spin-swap average). Domain walls are read from staggered column-column spin correlations and from a separate run with an edge pinning field.
- 8x4 torus, 4 holes: ONE filled stripe (charge period 8, spin period 16) = one antiphase wall on a ring of 8 -> cannot close. Two half-filled stripes (charge 4, spin 8; q = pi/2, 3pi/4) fit. Literature: ground state is the filled stripe; charge period 4 is "relatively high in energy" (Zheng et al., main text). Cylinder = real test, torus = control.
- 8 columns cannot separate exponential from power-law pairing decay.
- Zheng/Qin do not give 8x4 or 16x4 energies in the main text; infinite-cylinder numbers are not directly comparable to open 8x4.
  Width-4 DMRG value -0.76598(3) at wavelength 8 comes from a search summary of the supplement (Table S1, columns inferred): NOT verified yet.

## shell_analysis_8x4.py
- torus: 1+1 electrons in 6 orbitals at e=0; lowest at 2nd order: singlet, k=(0,0), 6 closed-shell determinants.
- cylinder: 1+1 in the ky=+-pi/2 doublet at e=-0.3473; lowest at 2nd order: singlet with ky=pi, 2 determinants of equal weight; triplet 0.0108 U^2/t higher.
- 16x4 cylinder: closed shell.

## Exact 4x4 (7,7), same doping (exact_4x4_doped.json)
- cylinder: E/N = -1.179801, -0.945588, -0.702100. Sector flips: ky=0 at U=2,4 and ky=pi at U=8 -> both sectors are run on 8x4.
- torus: -1.198210, -0.984037, -0.741802 (degenerate ground states: the Lanczos vector is a mixture).

## Test history
- First test run: 16x4 start state "failed". Cause: 80 % of random configurations are exact zeros of psi (symmetry-forbidden); all others exact to 1e-13. Test now picks configurations with weight.
- 32-bit check missed 5e-2 on one near-zero random configuration (7e-2); now weighted by |psi|^2, worst case still printed.

## Benchmarks (bench_stripe.jsonl), s/step and peak GiB, 2048 samples
8x4 cylinder 8 det 48ch 3 blocks: 6.1 s, 3.7 | general 2ne det 12.0 s | + x-reflection 13.3 s | small (4 det, 32ch, 2 blocks) 2.8 s
8x4 torus 7.0 s, 2.5 | x-shift by 4: 10.9 s | all x-shifts 31.8 s.   16x4: 56.8 s (chunk 512), 49.1 s (chunk 256), 3.2 GiB -> too slow at full size, smaller model needed
## Design error caught before use
A staggered edge field is odd under a y-shift by one row, so averaging over y-shifts would force <Sz> = 0. Edge-field runs use --mag: only (shift by b) x (swap)^b. Checked in chkmag.py.

## 4x4 validation of the first production setting (8 det, 48 ch, 3 blocks, damping 1e-2, lr 0.05, clip 1): FAILS THE GOAL AT U = 8
Right sector, frozen 262,144 samples, relative energy error / variance per site: U=2 2.7e-4 / 0.0026; U=4 1.35e-3 / 0.0110; U=8 8.05e-3 / 0.0426 (ky=pi). ky=0 at U=8 (wrong sector): 1.52e-2.
Hole profile and spin matrix at U=2,4 agree with exact (rms z 1.1, 1.5); at U=8 hole profile within 0.004, spin matrix within 0.007 (rms z 5.8: a real bias, not noise).
Two asymmetric-looking hole(x) values at ky=pi, U=8 (0.1501 / 0.1568) although the exact state is reflection symmetric.
Learning curve at U=8 is flat from step ~150 to 400 (0.71-0.78 %): more steps of the same will not fix it. The queued 8x4 runs were stopped after a few minutes; one-change-at-a-time tests in ablate_stripe.sh.

## One-change-at-a-time tests (ablate_stripe.log), exact 4x4 cylinder, U = 8, ky = pi, 250 MinSR steps, one seed each
Mean training energy error over the last 50 steps / variance per site:
base 0.973 % / 0.0509 | clip 10: 0.760 % / 0.0265 (erratic) | damping 1e-3: 1.030 % / 0.0376 | damping 1e-3 + lr 0.1 + clip 10 ("fast"): 0.396 % / 0.0153 | no spin penalty 0.806 % / 0.0348 | x-reflection 0.551 % / 0.0273 (2x cost) | 8192 samples in 256 chains: 1.504 % / 0.0678 (worse, erratic) | straight at U = 8 with 300 AdamW: 0.848 % / 0.0394 | same + general 2ne x 2ne determinant (gen): 0.372 % / 0.0216.
Conclusions: the spec's lr/damping/clip were limiting; the curriculum gives no visible gain here (0.973 with, 0.848 without; one seed); the general determinant helps by more than a factor 2. Fast + gen was not tested together -> ablate2_stripe.sh.
direct_walls0 gave no result: CUDA_ERROR_UNKNOWN at AdamW step 268 (15:10, 27 Dec). No sleep / driver-reset event found in the Windows system log; card worked again at once. All long runs now go through keep.sh (retry from the last checkpoint, only for driver errors).

## Second round (ablate2_stripe.log), 400 MinSR steps, U = 8, ky = pi
- fast, warm start, seed 1: training error 0.238 %, var/N 0.0123 (two driver errors on the way, resumed; log.jsonl holds repeated steps).
- fast + gen, straight at U = 8 (300 AdamW): training error 0.133 %, var/N 0.0080. Frozen 262,144 samples: E/N = -0.701234(46), error +1.23e-3, var/N 0.0087, S2 0.0074(30). MEETS the var/site < 0.015 goal on 4x4.
Driver errors at 15:10, 15:19 and 15:22 only (13 minutes), none in the 30 minutes after; cause unknown. Checkpoint interval cut from 50 to 20 steps.
Production (stripe_q4.sh): all runs gen + fast. ky = pi keeps the 2 -> 4 -> 8 curriculum, with 150 instead of 300 MinSR steps at U = 2 and 4 (time). The other runs start straight at U = 8 (the curriculum showed no gain on 4x4) with 600 MinSR steps.

## Bug found at the first production launch (27 Dec, 15:54): NaN gradients on 8x4, fixed
All 8x4 runs with the new settings stopped at step 0-5 with non-finite updates. Cause: the symmetric start states contain exactly singular determinants. safe_slogdet took the value from its own elimination and the gradient from jnp.linalg.inv, a second factorisation: rounding made the value "tiny", the inverse hit an exact zero pivot -> NaN (about 10 of 2048 configurations). Even finite gradients of such determinants carried a random factor (up to 2.5e7, median 1.4).
Fix (model_stripe.py): determinant and inverse from one LU, pivots below 1e-7 replaced by 1e-7 (1e-10 overflowed when several vanish), so det * inverse = adjugate. test_adjugate.py against exact 64-bit: see test_adjugate.log.
Determinant VALUES were always right: earlier measured energies stand. Training gradients of earlier runs were noisy near their symmetric start states only. Not reproduced: the partial 8x4 run from the morning, whose files were already deleted.
Known leftover (test_adjugate.log, 28x28 line "FAIL"): in 10 of 4000 random start-state matrices with one exactly zero pivot the GPU gradient is ~0 instead of the finite adjugate. Never NaN, never large. Exact zeros only exist in the symmetric start state, so accepted; not explained.
Gradients of 2048 sampled configurations: 0 non-finite for ky=pi, ky=0, torus and walls1 starts.

## 27 Dec 19:30, first 8x4 cylinder run (ky=pi) at U=8
- s/step rises with U (13.5 / 15.6 / 19.3 at U = 2 / 4 / 8) in jumps of ~1.9 s: the local energy only evaluates hops that exist, in padded batches; not throttling (2.5 GHz, 84 W, 72 C).
- At 100 of 800 steps var/N 0.06, like the 4x4 run at the same fraction of its schedule. S2 ~0.12, higher than 4x4 (0.015): watch.
- eval_stripe.py: U=8 measured first; convergence snapshots 65536 -> 16384 samples. Final measurements unchanged at 262144.

## 27 Dec 23:33, first frozen U=8 measurement, 8x4 cylinder ky=pi (runs/stripe_8x4_cyl_ky2/eval.json)
- E/N -0.730875(86), var/N 0.060 +- 0.025 (heavy tail; 0.024 without the top 0.1%): MISSES the 0.015 goal. S2 0.045(16). D 0.04170.
- One hole band in the middle, staggered spin correlation negative between opposite ends. U=0 control: free_control.py.
- Pair correlations from only 4096 configurations: d-wave sign at short distance, noise beyond 5 columns; re-measure with more configurations after the queue.

## 28 Dec 00:25, app restart
- The app session ended while the queue ran; the Linux processes survived. Queue stopped by hand between two snapshots and restarted detached (hidden wsl.exe, HUP/PIPE ignored), so it no longer depends on the app. Finished training and measurements were skipped; about 1 min of GPU time lost. First log: stripe_q4_part1.log.

## 28 Dec 01:39, driver error in the ky=0 run; probable cause of all driver errors
- CUDA_ERROR_UNKNOWN at AdamW step 56 of runs/stripe_8x4_cyl_ky0; keep.sh restarted it at 01:40:19 from the step-40 checkpoint (about 7 min lost).
- Windows Application log: LiveKernelEvent 141 (graphics driver timeout, nvlddmkm, bucket "Ada_UserOC") at 27 Dec 15:19, 28 Dec 00:25 and 01:39. CORRECTION of the 27 Dec note "no driver-reset event found": only the System log had been searched. The errors at 15:10 and 15:22 have no such event. The 00:25 event coincides with the queue being stopped by hand, so it may have been caused by that.
- The driver reports an active overclock (gpu_oc.py, read-only): +50 MHz core, +200 MHz memory. ASUS ProArt P16, Armoury Crate installed: probably its performance mode, not checked. Overclock as the cause: likely, NOT proven (hours of clean running with the same settings unless the mode changed).
- Black-screen reports 193 / 1A8 / 1B8 at 00:15-00:18, near the app restart (not a TDR of our run, which kept running).
- An unstable memory overclock could in principle also give silent wrong numbers. No sign of that: the exact 4x4 checks agree. Not tested directly.
- First frozen U=2 value, ky=pi: E/N -1.232444(26), var/N 0.0057, S2 0.009(3).

- 28 Dec 02:17: second driver error of the ky=0 run (LiveKernelEvent 141, UserOC, again), restarted 02:18:02 from AdamW step 140. Overclock still on (memory 8101 MHz).

## 28 Dec 03:50, third driver error of the ky=0 run
- LiveKernelEvent 141 again at 03:49:53 (UserOC). Run lengths between errors: 20, 37, 92 min. Resumed from MinSR step 100, first new step at 03:55:44.
- nvidia-smi hung for minutes after this reset (three calls closed by hand) while training went on. Not used for polling any more.
- Measurement made resumable (eval_new.py, saved every 65536 samples, fresh independent chains after an interruption, tied to the weights by hash); test: test_resume.py. Not installed until the test passes. Backup eval_stripe.py.bak2.
- 28 Dec 04:34: resumable measurement installed as eval_stripe.py after two CPU tests on the 4x4 run. test_resume.py: without interruption bit-identical to the old script; stopped after 2 of 4 batches it resumed, E -11.2195(274) vs -11.2157(210). test_main.py: whole script interrupted, resumed, save files removed, finished work skipped. (First try of test_resume.py failed on a CPU-only problem of the test itself.) Not yet run on the GPU at full size.

## 28 Dec 07:41, ky=0 run measured (runs/stripe_8x4_cyl_ky0/eval.json, 262144 samples)
- E/N -0.720912(72), var/N 0.045, D 0.04178, S2 0.089(11). ky=pi is 0.00996 t per site lower (0.32 t in total), so the queue chose ky=pi for walls1 and pin.
- CAVEAT: not the same schedule. ky=pi had the 2 -> 4 -> 8 curriculum and 800 MinSR steps, ky=0 started straight at U=8 (300 AdamW + 600 MinSR). At equal MinSR steps 500-599 the training energies are -0.73013(8) and -0.72079(9), gap 0.0093. Neither run had stopped falling (slopes -2.5(1.4)e-4 and -3.6(1.6)e-4 per 100 steps), far too slow to close the gap. Start/schedule against sector: walls1 (ky=pi, straight at U=8, same 300+600) is the control. No claim before that.
- Different state: holes [.0839 .109 .1544 .156 | mirrored], wide plateau; NO sign change: end-to-end staggered correlation +8.4e-3, |values| < 5.1e-3 for almost all pairs 3 or more columns apart; S(qx,pi) peaks at pi (0.572), not at 3pi/4, 5pi/4. So the wall is a property of the lower ky=pi state, not of every state the network finds.
- Driver errors 4 and 5 of this run at 06:36 and 06:50 (both LiveKernelEvent 141, UserOC). Five in total in this run. First full-size GPU use of the resumable measurement: finished normally in 1749 s, no interruption, save files removed (resuming itself still only tested on CPU).
- walls1 started 07:41:49; no driver error up to 08:22.

## 28 Dec 12:03, walls1 run: five driver errors, still training
- Restarts at 08:54, 09:08, 09:40, 10:34, 12:03; a LiveKernelEvent 141 (bucket Ada_UserOC) belongs to every one of them (08:53, 09:08, 09:40, 10:33, 12:02). Overclock still active (gpu_oc.py: +50 MHz core, +200 MHz memory). Rate about one per 50 min; ky2 had none in 8 h (27 Dec 16:23 - 28 Dec 00:25). What changed in between is not known.
- keep.sh allows 30 attempts per run; attempt 6 resumes from MinSR step 400.
- Interim (training energies, not a frozen measurement), MinSR steps 300-399: walls1 -0.72897(8), ky2 -0.72909(8), ky0 -0.71952(9). So the direct start at U=8 with the short schedule reaches the same energy as the curriculum in the ky=pi sector: the 0.01 gap to ky=0 is not a schedule effect. (Start state differs too: walls1 = filled-stripe mean field, ky0 = shell; a ky=0 run from another start was not done.)

## 28 Dec 14:20, walls1 measured (runs/stripe_8x4_cyl_walls1/eval.json, 262144 samples)
- E/N -0.730259(79), var/N 0.049 (misses 0.015), D 0.04178, S2 0.061(11). 0.00062(12) above ky2, which had 200 more MinSR steps and the curriculum; ky=0 is 0.0093-0.0100 above both. The sector gap is therefore not a schedule effect.
- Same picture as ky2: holes [.0537 .1025 .1549 .1772 .1774 .1615 .1108 .0621]; end-to-end staggered correlation -22.6(3)e-3 (ky2 -20.7(3)); corner block (cols 1-3 vs 6-8) -11.1e-3 (ky2 -10.3); S(qx,pi) peaks at 3pi/4, 5pi/4 (ratio to pi 1.048, ky2 1.047). ky=0: +8.4e-3, +3.0e-3, 0.807.
- CAVEAT: walls1 STARTED from a filled-stripe mean-field state, ky2 from the plain closed shell. So walls1 alone does not show that a stripe forms by itself; ky2 does, and walls1 shows both starts end in the same place.
- Imperfection: holes are not mirror symmetric although the lattice is (walls1 up to 0.0085, about 14 sigma; ky2 up to 0.0046). Statistical error bars therefore understate the real uncertainty of the profile: use about 0.005 per column.
- Pairing (4096 configurations each) is NOT reproduced beyond the nearest bonds: vv connected at r=1,2,3: ky2 1.18(35) 1.50(34) 1.45(55), walls1 0.25(38) 0.39(28) 0.03(48), ky0 -0.62(42) 0.39(24) -0.20(41), e-3. Only vh at 1.5 (-1.9 to -2.0(2)) and 2.5 (about -0.75 to -1.0) agree in all three. The earlier "d-wave sign at short distance" for vv must not be used; re-measure all with many more configurations.
- Driver errors at 12:58, 13:05 (training) and 13:44 (measurement), all UserOC; eight in this run. The measurement crashed before its first save, so it simply started again: resuming a half-done measurement is still untested on the GPU. Overclock still on at 14:21.

## 28 Dec 15:42, edge-field test measured (runs/stripe_8x4_cyl_pin/eval.json, 262144 samples)
- Staggered field h=0.25 on the LEFT edge only, started from the ky2 weights, spin swap symmetry off, no spin penalty, 300 MinSR steps, no driver error in 81 min (overclock still on).
- Staggered <Sz> per column (Sz units, max 0.5): +.377 +.250 +.137 +.025 | -.017 -.095 -.142 -.203, errors <= .0007. One smooth sign change between columns 4 and 5, where the holes are (.184 .186). The far edge has no field and still carries -.203: a direct, local view of the antiphase wall.
- Control, U=0 with the same field, exact: +.092 +.004 +.042 -.021 +.021 -.039 +.006 -.050: no smooth wall, signs alternate, four times smaller at the field edge (pin_look.py).
- E/N -0.739308 INCLUDES the field energy (-0.01178 per site); without it -0.727529, above ky2 as it must be. S2 1.91: not a singlet, expected with a field. Holes lean to the right (.037 left edge, .063 right edge), expected with a one-sided field.
- Not fully converged: training energy still falling 5.9(1.4)e-4 per 100 steps. One field strength only, no extrapolation to zero field: sizes of <Sz> are not zero-field values.

## 28 Dec 15:43, torus started (ky=0)
- ky=0 is the weak-coupling prediction for the torus (shell_analysis_8x4.py: lowest singlet at k=(0,0)), as ky=pi was for the cylinder. ky=pi on the torus is NOT run. On the cylinder ky=0 showed no wall either, so torus against ky=pi cylinder changes two things at once (boundary and sector): say so in the report.

## 28 Dec 16:09, pairing: exact reference and a bigger measurement
- GAP found: the pair-correlation code had never been compared with a known answer (the docstring of exact_4x4_doped.py claims it, but no pairing was computed there). exact_pairs.py now computes it from the exact 4x4 cylinder ground state (7,7), U=8, with separate code: exact_pairs_4x4.json.
- Exact P e-3: vv 2.310, .307, .032 at r=1,2,3; vh -1.307, .044 at 1.5, 2.5. Connected: 1.672, .274, .030; -1.180, .051. Old sampled values (abl_fast_gen, 4096): vv 2.92(84) .58(77) -.64(62); vh -.78(36) -.06(50): compatible, but the errors are too large for a sharp test.
- pair_stripe.py: resumable, fixed time budget, removed pair always on a rung. Same configurations: rung-rung and one-body numbers identical to eval_stripe.off_diagonal (difference 0). First run of test_pairs.py failed in its restart part because its time budget was already used up (test's fault); test_pairs2.py repeats that part.
- stripe_q5.sh: after the main queue 0.25 h on the 4x4 state (sharp test against the exact values), then 3 h shared by ky2, walls1, ky0 and the torus.

## 28 Dec 20:30, restart in gentle mode (user asked for less GPU stress, smaller batches)
- 19:53 Windows was shut down (SlideToShutDown.exe, event 1074); torus stopped at step 427, checkpoint 420, about 8 steps lost. Not a GPU error. Torus crashes so far: 16:40, 17:24.
- gentle.py (GENTLE=1.5): work cut into pieces of 16 x 512 configurations, rest 1.5 x the working time after each piece. Same samples: local energies and S2 identical to the old mode (difference equal to old mode repeated: median 8.5e-6, max 4.4e-4).
- FOUND: inner batch 256 instead of 512 changes single local energies by median 7e-3, max 0.1 (mean 1.6e-4 total, 5e-6 per site), also in the OLD code. Kept 512 for comparability. Which one is closer to exact arithmetic: to be checked in double precision.
- GPU: old 82 W mean, 70 C, 18.4 s/step; gentle 43 W mean, 58 C, 49.4 s/step. Peaks still reach about 94 W. Energies after the restart -0.7603 +- .0006, as before.
- stripe_q6.sh replaces q4/q5: torus, its measurement (sampling batches 16384 instead of 65536), pairing 0.42 h (4x4) and 5 h (8x4); hours include the rests, so about 2 h of real work instead of 3.

## 28 Dec 23:58, torus measured (runs/stripe_8x4_pbc/eval.json, 262144 samples, ky=0, direct U=8, 300 Adam + 600 MinSR)
- Training done 22:52 (no driver error since the 20:23 restart), measurement 22:52-23:57 in gentle mode.
- E/N -0.760897(65); var/N .0374 (trimmed .0233), misses .015; D .04333(8); S2 .122(13); Rhat .9999.
- Holes per column .1258 .1257 .1273 .1275 .1235 .1208 .1228 .1266 (stat .0005): flat to within +-.004, as translation demands; the leftover unevenness is a variational error (x translation is not imposed).
- UNEXPECTED: staggered column correlation by distance 0..4, e-3: 92.8 30.2 0.8 -7.5 -13.1 (spread over start column up to 1.7). Sign flip half way round the ring. S(3pi/4,pi)/S(pi,pi) = 1.255(5), larger than on the cylinder (1.047). U=0 on the same torus: 42.7 5.8 -.3 .3 -.3, peak at (pi,pi), so NOT a filling/shell effect (torus_control.py).
- Meaning: spin modulation of period 8 = two antiphase walls on a ring of 8 (one wall cannot close). Charge would then have period 4, i.e. peak at (pi/2,0): N(q) shows none (.146 at pi/2, .182, .193 at pi, smooth). So: antiphase spin correlations yes, charge order not seen. My expectation "torus = control without walls" was wrong.
- Same sector ky=0 on the cylinder shows NO flip (+8.4 end to end), so the boundary matters for ky=0. ky=pi on the torus not run.
- 4x4 pairing check started 23:57, 8x4 pairing after it.

## 29 Dec 00:10, precision of the local energy (precision_stripe.py, runs/precision_stripe.json)
- 256 configurations of the torus state, reference = 64-bit on the CPU. GPU 32-bit: batch 512 median |dE| 8.6e-3 (total), max .034, mean -9e-7 per site; batch 256 median 1.2e-2, max .078, mean -6e-6 per site. CPU 32-bit: median 4.6e-5. So neither GPU batch size is "right"; 512 is slightly closer; the mean shift is far below the statistical error 6.5e-5. Energies stand.
- GPU 32-bit is ~200 times coarser than CPU 32-bit. Probably reduced-precision (TF32) matrix products on the GPU; NOT tested.
- Zheng et al. PDF searched: no width-4 energy at lambda=8 is printed (only the range -0.767+-.004). -0.76598(3) stays unverified and is not used.

## 29 Dec 00:15, report built except pairing
- stripe_lib.py (data, controls, figures), make_report_stripe.py (PDF, 8 pages), stripe_profiles.png. Pairing parts are PENDING boxes. After the runs: check runs/val_pairs_4x4/pair_more.json against exact_pairs_4x4.json FIRST, then write pair_text.json (keys summary, check, result [list], lit) and run make_report_stripe.py again.
- GPU in the gentle measurement: 25-65 W, 66-71 C (training was 43 W, 58 C).

## 29 Dec 00:23-00:40, BUG in the pair-correlation code found and fixed
- 4x4 check (32768 configurations) finished: connected values agreed with exact (chi2 2.6 for 5), BUT the subtracted part P - connected was 5.4 times too small at every distance (.118 vs .638 e-3 at r=1). So the pass was accidental.
- Cause: Mover in eval_stripe.py. For a one-electron move it "moved" the other spin from site 0 to site 0, which PUTS an electron on site 0 if it was empty. The one-body matrix G was wrong for about half of all configurations. Kinetic energy from G: 0.42-0.60 of the measured one in every run. Real two-electron moves were always right.
- Wrong because of it: every "connected" pair number so far (eval.json: pair.*_conn, G_up, G_dn, all runs) and the 4x4 comparison of 28 Dec. NOT affected: energies, variance, D, S2, holes, spin and charge correlations, S(q), N(q), and the full (not connected) pair values P.
- Fix + test_mover.py: 3x4 open cylinder, 3+3 electrons, random network, all 48400 configurations summed, compared with operator algebra. Old code: G error 1.7e-2, pairs 4.8e-9. New code: 1.5e-8 and 4.8e-9, kinetic energy identical. No sampling noise in this test.
- Lesson: exact_pairs comparison on 28 Dec was called "compatible" with errors too large to see this. The kinetic-energy identity is now computed in every pair_more.json (kin_from_G, kin_measured).
- 4x4: the 8 old batches keep their pair data, G only from new batches (gver=2); budget raised to 0.85 h. Full P at r=1 was 1.61(24) against exact 2.31 (3 sigma, others fine): watch it with the doubled data. 8x4 had no finished batch yet: nothing lost there but 2 minutes.
- Queue restarted 00:35. Old logs: runs/pairs_*_before_fix.log.

## 29 Dec 01:01-01:23, repeated 4x4 pairing check and what it showed
- 65536 configurations, fixed code: kinetic energy from the matrix -15.996 against -15.999 measured. Connected e-3: vv .97(17) .23(21) -.54(32), vh -1.23(16) -.30(28). Against exact 1.672 .274 .030, -1.180 .051: chi2 21.8 for 5, vv at r=1 is 4 sigma low. NOT a pass.
- Paused the 8x4 run (01:02-01:13) and evaluated the network on all configurations (enum_4x4.py: 32.7 million evaluations, 457 s gentle, rest by y-shift symmetry, checked to 3e-6 on 4000 random ones; enum_pairs.py).
- Network state WITHOUT sampling: overlap^2 with the exact state .99751, E -11.21996 (exact -11.23360). Connected: vv 1.151 .309 .054, vh -1.376 -.001. Sampled values agree with these (z -1.1 -.4 -1.9 +.9 -1.1, chi2 6.7 for 5).
- So: code right, sampling and its error bars right, but the STATE has 31 % too little vv at r=1 and 17 % too much vh at r=1.5 although its energy is only .12 % off. On 8x4 the state is worse (var/N 4-7 times larger), so pair values there carry a systematic error of at least this size that no amount of sampling removes.
- 8x4 pairing restarted 01:13:25 (5 h budget, ends about 06:20).
- 01:32: first 8x4 batch (4096 configurations) took 1126 s, more than half of it for the one-body matrix, which is only needed once per run. pair_stripe.py now measures it in the first batch of each run only (test_mover.py still ALL OK). Restarted 01:35, the finished batch is kept. End still about 06:20.

## 29 Dec 06:28-07:00, 8x4 pairing finished and judged
- Pairing run ended by itself 06:28 ("PAIRS DONE"), no driver errors. 6 batches (24576 configurations) for ky2, walls1, ky0; 5 (20480) for the torus. Later batches took ~749 s, not the expected 8-9 min.
- Kinetic check, one-body matrix against direct: -33.85(13)/-34.06, -34.03(14)/-34.06, -33.72(13)/-33.76, torus -35.52(4)/-35.44. All within 2 sigma. G comes from 4 bins only.
- pair_signal.py (runs/pair_signal.json), one jackknife number: d-wave = vv minus vh, connected, averaged over distances >= 2, e-3: ky2 .201(69), walls1 .154(47), ky0 .246(34), torus .151(65). s-wave (plus sign): -.020(45), .034(61), -.007(50), torus -.188(85).
- Verdict: weak d-wave pattern beyond neighbours in the cylinder states; no stripe effect shown (ky0 minus mean of the ky=pi runs = 1.3 sigma); torus undecided; no decay length; vv at r=1 is about -1.1e-3 on 8x4 but +1.67e-3 (exact) on 4x4, unexplained. State error unknown, 31 % at r=1 on 4x4. Not evidence for superconductivity.
- Consistency: ky2 against walls1 chi2 9.1/13; halves 18.1, 16.0, 20.7 for 13; torus 14.4 for 7 (p about .045).
- report_stripe.pdf final, 10 pages, nothing pending. runs/psi_net_4x4.npy (temporary, 523 MB) deleted; enum_4x4.py makes it again in about 8 min of GPU time.
