# Hubbard model with neural quantum states, on one laptop GPU

A neural network is trained to be the ground-state wavefunction of the two-dimensional Hubbard model. The project goes in three steps, from a lattice where the exact answer is known to one where stripes and pairing can be looked for:

| Part | Lattice | Electrons | Question | Report |
|---|---|---|---|---|
| 1 | 4×4, periodic | 8 up, 8 down (half filling) | Does the method reach the exact answer? | [full, 17 pages](Hubbard_NQS_Report_Full.pdf), [short, 7 pages](Hubbard_NQS_Report.pdf) |
| 2 | 6×6, periodic | 18+18 (half filling) and 16+16 (doped) | Does it hold where exact diagonalisation is impossible? | [24 pages](report_6x6.pdf) |
| 3 | 8×4, open cylinder and torus | 14+14 (1/8 hole doping), U/t = 8 | Are there stripes? Is there d-wave pairing? | [10 pages](report_stripe.pdf) |

Everything ran from 25 to 29 December 2026 on an RTX 4070 Laptop GPU with 8 GB of memory. The repository holds the code, trained weights, training logs, measurements, lab notes and reports, **including the runs that failed**.

**In short**

- **4×4:** energies within 0.004 %, 0.012 % and 0.024 % of the exact values at U/t = 2, 4, 8, with at least 99.977 % overlap with the exact state.
- **6×6, half filling:** energies 0.024 %, 0.018 % and 0.12 % above published quantum Monte Carlo (AFQMC). At U/t = 4 and 8 that is within about one AFQMC error bar.
- **8×4, doped:** on the open cylinder the spin pattern reverses across a band of holes, which is one stripe. This is a sign of stripes, **not proof of stripe order**.
- **Pairing:** a weak d-wave pattern, about equally strong with and without the stripe. It is **not evidence for superconductivity**.

This is a documented and checked laptop study, not a claim of a new method, a record or a discovery.

## Contents

1. [The model](#1-the-model)
2. [The method](#2-the-method)
3. [Part 1: 4×4 against the exact answer](#3-part-1-44-against-the-exact-answer)
4. [Part 2: 6×6](#4-part-2-66)
5. [Part 3: stripes and pairing on 8×4](#5-part-3-stripes-and-pairing-on-84)
6. [What went wrong](#6-what-went-wrong)
7. [What is not shown](#7-what-is-not-shown)
8. [Install and run](#8-install-and-run)
9. [Repository map](#9-repository-map)
10. [References](#10-references)
11. [How this was made](#11-how-this-was-made)
12. [License](#12-license)

## 1. The model

```math
H = -t \sum_{\langle i,j\rangle,\sigma} \left( c^\dagger_{i\sigma} c_{j\sigma} + \mathrm{h.c.} \right) + U \sum_i n_{i\uparrow} n_{i\downarrow}
```

Electrons hop between neighbouring sites (strength t = 1, the unit of all energies here) and pay an energy U when two of them share a site. Small U spreads the electrons out like waves. Large U keeps them apart and makes neighbouring spins point in opposite directions. With some electrons removed (doping), published work at U/t = 8 finds *stripes*: lines rich in holes, across which the up-down spin pattern reverses.

The difficulty is size. The wavefunction needs one number for every arrangement of the electrons: 165,636,900 of them on 4×4, and 8.2×10¹⁹ on 6×6 at half filling.

## 2. The method

**Wavefunction.** The network takes one arrangement of electrons and returns one number:

```math
\psi(n) = \sum_{g} \chi_g\, e^{J(gn)} \sum_k w_k \det\left[ \phi_k(g\,r_i;\, gn) \right]
```

- **Slater determinants** give the sign change when two electrons are exchanged. They start from the U = 0 solution.
- **Backflow:** a convolutional network makes every orbital depend on where all other electrons are.
- **Jastrow factor J:** a positive correction for correlations.
- **Symmetry:** the sum over g averages over lattice shifts and the exchange of up and down spins.

| | Part 1 (4×4) | Part 2 (6×6) | Part 3 (8×4) |
|---|---|---|---|
| Parameters | 24,834 | 44,522 (43,994 doped) | 187,080 |
| Determinants | 2 | 2, with orbitals of fixed momentum | 8 general 28×28, up and down share one matrix |
| Averaged over | 16 shifts × spin swap | 36 shifts × spin swap, optional rotations and mirrors | 4 shifts around the cylinder × spin swap |
| Code | `model.py` | `model_6x6.py` | `model_stripe.py` |

**Training.** Electron arrangements are drawn from |ψ|² with Markov chains, and the average energy is lowered: first with AdamW, then with MinSR, a natural-gradient method that suits few samples and many parameters. In parts 1 and 2 the weights from U/t = 2 start the run at 4, and those start the run at 8. After the first 6×6 run failed (section 4), a penalty of 0.1·S² was added to hold the total spin near zero.

**Measurement.** Reported numbers never come from the training average. The weights are frozen and measured on fresh samples with a new random seed: 524,288 samples in part 1, 262,144 in parts 2 and 3, and 20,480 to 24,576 configurations for pairing.

**Notation.** Digits in brackets are the statistical error of the last digits: −0.730875(86) means −0.730875 ± 0.000086. Unless noted, energies are per site in units of t.

## 3. Part 1: 4×4 against the exact answer

The exact ground state was computed first with the Lanczos method (`exact_diag.py`).

| U/t | Network, total energy | Exact, total energy | Relative error | Overlap with exact | Doubly occupied sites (exact) |
|---|---|---|---|---|---|
| 2 | −18.01691(10) | −18.01757 | 3.7×10⁻⁵ | 99.994 % | 16.08 % (16.08 %) |
| 4 | −13.62018(20) | −13.62185 | 1.2×10⁻⁴ | 99.980 % | 11.49 % (11.51 %) |
| 8 | −8.46685(25) | −8.46888 | 2.4×10⁻⁴ | 99.977 % | 5.34 % (5.35 %) |

Final training took 39 minutes and 0.46 GiB of GPU memory. Spin correlations agree with the exact ones to 0.0005 at every distance.

**Main lesson.** The first version was stuck at an error about 140 times larger. At U = 0 half filling has no unique ground state, and the starting state mixed total spins 0, 1, 2 and 3. Building a pure spin-0 start raised the overlap before training from 0.415 to 0.856 and removed the stall.

![4x4 training history, error against the exact energy, and variance extrapolation](hubbard_4x4_convergence.png)

## 4. Part 2: 6×6

| Case | Network energy | Reference | Gap | Double occupancy | S(π,π) | S² |
|---|---|---|---|---|---|---|
| half filling, U/t = 2 | −1.151308(14) | AFQMC −1.15158(14) | 0.024 % (2.0 σ) | 0.17414 | 0.899 | 0.003(1) |
| half filling, U/t = 4 | −0.857206(20) | AFQMC −0.85736(25) | 0.018 % (0.6 σ) | 0.12121 | 1.398 | −0.001(6) |
| half filling, U/t = 8 | −0.527156(26) | AFQMC −0.52778(56) | 0.12 % (1.1 σ) | 0.05389 | 2.150 | 0.015(5) |
| doped, U/t = 2 | −1.224678(22) | none found | – | 0.14130 | 0.499 | 0.010(5) |
| doped, U/t = 4 | −0.987352(40) | none found | – | 0.09764 | 0.713 | 0.042(6) |
| doped, U/t = 8 | −0.721938(61) | CPMC −0.7272(5) | 0.72 % | 0.04333 | 0.958 | 0.036(16) |
| doped, U/t = 8, extra symmetry stage | −0.722668(55) | CPMC −0.7272(5) | 0.62 % | 0.04334 | 0.957 | −0.02(5) |

σ is the published AFQMC error bar. AFQMC is exact within its error bars at half filling. CPMC is approximate and is not a bound. A 150-step optimiser test ended lower still at half filling and U/t = 8: −0.527337(22).

**Main lesson: a good energy does not guarantee a good state.** The first half-filled run had the wrong total spin (S² about 0.5). Its energy was off by only 0.12 %, but S(π,π) came out as 1.17 instead of 2.15. Stronger damping and the spin penalty fixed it. Both runs are kept: `runs/hubbard_6x6_hf` (failed) and `runs/hubbard_6x6_hf2` (corrected).

**Stripes on 6×6:** no sign seen, but a period-8 stripe does not fit on this lattice, so this excludes nothing.

![6x6 results](hubbard_6x6_results.png)

## 5. Part 3: stripes and pairing on 8×4

Four holes in 32 sites, U/t = 8. The *cylinder* is open along the 8 columns and periodic around the 4 rows. The *torus* is periodic both ways. ky is the momentum around the cylinder.

| State | Energy | Variance per site | S² | End-to-end spin (10⁻³) | S(3π/4,π) / S(π,π) |
|---|---|---|---|---|---|
| cylinder, ky = π | −0.730875(86) | 0.060(25) | 0.045(16) | −20.7(3) | 1.047(4) |
| cylinder, ky = π, stripe start | −0.730259(79) | 0.049(14) | 0.061(11) | −22.6(3) | 1.048(4) |
| cylinder, ky = 0 | −0.720912(72) | 0.045(3) | 0.089(11) | +8.4(3) | 0.807(3) |
| torus, ky = 0 | −0.760897(65) | 0.037(2) | 0.122(13) | no ends | 1.255(5) |

*End-to-end spin* is the staggered spin correlation between the first and last column. A plain up-down pattern keeps the same sign everywhere, so a negative value means that the pattern reverses on the way. Torus and cylinder energies are not comparable, because the torus has 64 bonds and the cylinder 60.

![Hole density, spin correlation, edge-field response, structure factors and pairing on 8x4](stripe_profiles.png)

### 5.1 Stripes

- **The cylinder has one antiphase wall.** The ends have opposite spin patterns, and the holes gather where the flip is. A second run from a different start gives the same picture. Without interaction the end-to-end correlation is zero.
- **The hole band alone is weak evidence.** Open ends push holes to the middle even at U = 0. What counts is that the spins flip across the band, while the ky = 0 state has a similar band and no flip. That state lies 0.0093 to 0.0100 t per site higher.
- **A field on the first column makes the flip visible.** The staggered spin goes from +0.377 in column 1 to −0.203 in column 8 and changes sign between columns 4 and 5.
- **The torus was a surprise.** It was planned as a control without walls, because one wall cannot close on a ring of 8. Its spin pattern also reverses half way round, with a peak at (3π/4, π), which fits two walls. The matching charge peak was not found, and there is only one run.

### 5.2 Pairing

The quantity is the *connected* correlation between singlet pairs on two bonds: the full value minus what independent electrons would give. In a d-wave pattern, vertical with vertical bonds is positive and vertical with horizontal is negative. The table averages over all distances of 2 columns or more.

| State | d-wave (10⁻³) | s-wave (10⁻³) |
|---|---|---|
| cylinder, ky = π | 0.201(69) | −0.020(45) |
| cylinder, ky = π, stripe start | 0.154(47) | 0.034(61) |
| cylinder, ky = 0 | 0.246(34) | −0.007(50) |
| torus, ky = 0 | 0.151(65) | −0.188(85) |

- On the cylinder the d-wave part is 3 to 7 error bars above zero. The difference between states with and without the stripe is 1.3 error bars, so **no effect of the stripe is shown**. The torus is undecided.
- **The error bars are statistical only.** On the exactly solvable 4×4 cylinder the network reached 99.75 % overlap and 0.12 % energy error, yet its nearest vertical pair value was 31 % too small. The 8×4 states are less accurate, and their pairing error is unknown.
- **Unexplained:** the nearest vertical-vertical value is negative on the 8×4 cylinder (about −1.1×10⁻³) but positive on 4×4 (exact: +1.67×10⁻³).
- Eight columns are too few to tell slow from fast decay. Large published calculations find exponentially decaying pairing in this model [8]. Nothing here contradicts that.

## 6. What went wrong

The reports describe each of these in detail. The lab notes ([6×6](notes_6x6.md), [8×4](notes_stripe.md)) keep the wrong turns and withdrawn claims as they happened.

| Problem | Effect | What was done |
|---|---|---|
| 4×4: start state mixed several total spins | Stuck at an error 140 times the final one | Exact shell analysis, pure spin-0 start |
| 4×4: R-hat limit impossible to meet | False alarm about sampling | Showed that perfect random numbers fail it too; fewer, longer chains |
| 6×6: the plan assumed a closed shell | (18,18) has 63,504 tied states at U = 0 | Degenerate perturbation theory, two-angle spin projection |
| 6×6: first half-filled run had the wrong spin | S(π,π) almost halved, energy looked fine | Damping and spin penalty, full rerun, both reported |
| 6×6: variance extrapolation overshoots | Lands 3.2 σ below AFQMC at U/t = 4 | Not used as a result |
| 6×6: a symmetry check that could not fail | It proved nothing | Replaced by a check that can |
| 8×4: requested optimiser settings too cautious | 0.8 % error on 4×4, no progress | One-change-at-a-time tests, 0.12 % error |
| 8×4: broken gradients | Training stopped within 5 steps | Value and gradient now come from one factorisation |
| 8×4: **bug in the pairing code** | The subtracted part was wrong in every run | Fixed, tested to 10⁻⁷ without sampling noise, all earlier connected values discarded |
| Graphics driver resets | 18 interruptions in part 3 | Automatic restart from checkpoints (`keep.sh`). An active overclock is the likely cause, not proven |

## 7. What is not shown

- **Stripe order.** 8×4 holds one stripe period, so it cannot show that the pattern repeats.
- **Superconductivity.** Neither shown nor excluded by these data.
- **The infinite lattice.** There is no finite-size scaling.
- **The variance goal of part 3** (below 0.015 per site) was missed at U/t = 8: 0.037 to 0.060.
- **The 16×4 lattice** was planned as an optional extra. It was timed and not run, because it was too slow on this laptop.
- **Run-to-run scatter.** Most runs used one random seed. Only the ky = π cylinder has two independent starts.

## 8. Install and run

Developed on Windows 11 with Ubuntu under WSL2, Python 3.12, JAX 0.12.1, NetKet 3.23.0, Flax 0.12.12 and Optax 0.2.9. All versions are pinned in [requirements.lock.txt](requirements.lock.txt). It should also run on plain Linux with an NVIDIA GPU, but this was not tested.

```bash
git clone https://github.com/zainkhan20078-spec/hubbard-nqs.git
cd hubbard-nqs
bash install_env.sh                    # needs uv (https://docs.astral.sh/uv), creates ~/nqs_env
./w.sh python setup_check.py           # GPU visible, memory limit active?
```

`install_env.sh` pins JAX, NetKet and Flax and takes current versions of the rest, and it rewrites `requirements.lock.txt`. For exactly the versions used here, restore that file with `git checkout requirements.lock.txt` and run `uv pip install -r requirements.lock.txt` inside `~/nqs_env`.

`w.sh` runs a command inside that environment. From Windows, put `wsl -d Ubuntu -- bash` in front of it. For checks without a GPU, set `JAX_PLATFORMS=cpu`.

**Look at finished results.** The logs and measurements are plain JSON: `runs/<name>/log.jsonl` is the training history and `runs/<name>/eval.json` the frozen measurement. This recomputes the pairing averages of section 5.2 in seconds, without a GPU:

```bash
JAX_PLATFORMS=cpu ./w.sh python pair_signal.py
```

**Repeat a run.** Use new output names, otherwise a finished run is detected as complete.

```bash
# part 1: exact answer (writes about 2 GB to ~/hubbard_ed), then training
./w.sh python exact_diag.py --vec
./w.sh python train_curriculum.py --out runs/new_4x4

# part 2: main doped run, then its measurement
./w.sh python train_6x6.py --out runs/new_doped --ne 16 --adam 300 --sr 200 300 450 \
    --lr_sr 0.05 --diag_shift 1e-2 --spin_pen 0.1 --seed 31
./w.sh python eval_6x6.py --run runs/new_doped

# part 3: torus, then its measurement
./w.sh python train_stripe.py --out runs/new_torus --pbc --Us 8 --stages C \
    --adam 300 --sr 600 --gen --diag_shift 1e-3 --lr_sr 0.1 --clip 10
./w.sh python eval_stripe.py --run runs/new_torus --no_snaps
```

The exact settings of the main runs are in each `config.json` (a few early 4×4 tests have only a log), and the job sequences are in `queue*.sh` and `stripe_q*.sh`.

| Run | Training time | Peak GPU memory |
|---|---|---|
| 4×4, all three U/t | 39 min | 0.46 GiB |
| 6×6 half filling, corrected | 110 min | 0.76 GiB |
| 6×6 doped, plus symmetry stage | 95 + 37 min | 0.75 / 2.44 GiB |
| 8×4, one state | 5 to 7 h | 4.3 GiB |

**Low-power mode.** `GENTLE=1.5` cuts GPU work into small pieces with rests between them. It lowered the average from 82 W to 43 W, gave the same numbers and took about 2.7 times as long. See `gentle.py`.

**Rebuild the PDFs.** Run `bash pdf_env.sh`, copy `segoeui.ttf`, `segoeuib.ttf`, `segoeuii.ttf` and `consola.ttf` from `C:\Windows\Fonts` to `report_assets/fonts/` (Microsoft's licence does not allow including them here), then:

```bash
~/report_env/bin/python make_report_stripe.py
```

## 9. Repository map

The scripts import each other and use relative paths, so they sit together in the top folder.

| Purpose | Part 1 | Part 2 | Part 3 |
|---|---|---|---|
| Starting-state analysis | `shell_analysis.py` | `shell_analysis_6x6.py` | `shell_analysis_8x4.py` |
| Network and local energy | `model.py` | `model_6x6.py` | `model_stripe.py` |
| Training | `train_curriculum.py` | `train_6x6.py` | `train_stripe.py` |
| Measurement | `analyze.py`, `precise_eval.py` | `eval_6x6.py`, `spin_check.py`, `c4v_check.py` | `eval_stripe.py`, `pair_stripe.py`, `pair_signal.py` |
| Exact results and controls | `exact_diag.py`, `ed_symmetry.py` | `irrep_energy.py`, `precision_check.py` | `exact_4x4_doped.py`, `exact_pairs.py`, `free_control.py`, `torus_control.py` |
| Tests | `test_model.py`, `test_recovery.py` | `test_model_6x6.py`, `test_mirror.py`, `test_spin2.py` | `test_stripe.py`, `test_mover.py`, `test_adjugate.py`, `enum_4x4.py`, `enum_pairs.py` |
| Live browser view | `viewer.py`, `viewer.html` | `viewer_6x6.py`, `viewer_6x6.html`, `viewer_3d.html` | – |
| Report | `make_report.py`, `make_report_full.py` | `make_report_6x6.py` | `stripe_lib.py`, `make_report_stripe.py` |

**Main folders in `runs/`**

| Folder | Contents |
|---|---|
| `main` | Final 4×4 run |
| `hubbard_6x6_hf`, `hubbard_6x6_hf2` | 6×6 half filling: failed run, corrected run |
| `hubbard_6x6_doped`, `hubbard_6x6_doped_c4v` | 6×6 doped: main run, extra symmetry stage |
| `p6_*`, `d6_*`, `c4v_*` | 6×6 optimiser, starting-state and symmetry tests |
| `stripe_8x4_cyl_ky2`, `stripe_8x4_cyl_walls1`, `stripe_8x4_cyl_ky0` | 8×4 cylinder: ky = π, ky = π from a stripe start, ky = 0. In the code `ky2` means momentum index 2, which is π |
| `stripe_8x4_cyl_pin`, `stripe_8x4_pbc` | 8×4 cylinder with the edge field, 8×4 torus |
| `stripe_val4x4_*`, `val_pairs_4x4`, `val_4x4_bloch` | Checks against exact 4×4 results |
| `abl_*`, `ab_*`, `ab2_*`, `h_*` | Tests that change one setting at a time |

In a run folder, `*.msgpack` files are weights: `snap_*` are snapshots during training and `stage*_sr` is the end of a stage. `stageC_sr.msgpack` is the final U/t = 8 state.

Also here: `old_versions/` keeps scripts from before later fixes. **Do not use them for results:** the `.premoverfix` files contain the pairing bug. Short scripts such as `cmp_*.py`, `peek*.py` and `look.py` are one-off checks from the work.

**Left out:** the fonts named above, and `shell_6x6_doped.npz` (91 MB, remade by `shell_analysis_6x6.py`, not read by any script). Personal folder paths in the log files were replaced by `.`; nothing else in them was changed.

## 10. References

1. M. Qin, H. Shi, S. Zhang, Phys. Rev. B 94, 085103 (2016), [arXiv:1605.09421](https://arxiv.org/abs/1605.09421). AFQMC energies at half filling, Table IV.
2. [arXiv:cond-mat/9809040](https://arxiv.org/abs/cond-mat/9809040). CPMC energy for 16+16 electrons on 6×6.
3. J. P. F. LeBlanc et al. (2015), [arXiv:1505.02290](https://arxiv.org/abs/1505.02290). Results for the infinite lattice, background.
4. Huang, Ou, Ozolins, *Neural Network Backflow with Low-Rank Multi-Determinant Updates*, [arXiv:2609.26544](https://arxiv.org/abs/2609.26544). Another neural-network result on 6×6.
5. Zhou, Zhou, Liu, *Locality-Induced Hierarchical Backflow Wavefunctions*, [arXiv:2606.00924](https://arxiv.org/abs/2606.00924). Another neural-network result on 6×6.
6. Du, Chen, Chan, [arXiv:2506.08329](https://arxiv.org/abs/2506.08329). Open boundaries, not comparable with the periodic 6×6 here.
7. B.-X. Zheng et al., *Stripe order in the underdoped region of the two-dimensional Hubbard model*, Science 358, 1155 (2017), [arXiv:1701.00054](https://arxiv.org/abs/1701.00054).
8. M. Qin et al., *Absence of superconductivity in the pure two-dimensional Hubbard model*, Phys. Rev. X 10, 031016 (2020), [arXiv:1910.08931](https://arxiv.org/abs/1910.08931).

The software is built on [JAX](https://github.com/jax-ml/jax), [Flax](https://github.com/google/flax), [Optax](https://github.com/google-deepmind/optax) and [NetKet](https://github.com/netket/netket).

## 11. How this was made

The repository owner set the goals and constraints. The code, runs, analysis and reports were produced with Claude Code, an AI coding assistant, on the owner's laptop. The work has not been peer reviewed. The checks against exact results are in the reports and can be repeated from this repository.

## 12. License

[MIT](LICENSE), for everything in this repository: code, trained weights, data, notes, figures and reports.
