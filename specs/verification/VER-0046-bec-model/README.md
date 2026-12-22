# VER-0046: DR-012 (`bec_model`), verification (NOT validation)

- Date: 2026-12-22. Requirement / design: DR-012 (R1-R8, AC-1..AC-9), ADR-0012, DES-0008. Code: this worktree on develop `b64adf1f` (stage a and stage b, uncommitted at the time of writing). Test file: `tests_pytest/test_bec_model.py` (30 tests, 6 of them `slow` with the requester's real models).
- Environment: RTX A6000 (sm_86), CUDA 12.3 (`nvcc` 12.3.103), release build `cd src && make CUDA_ARCH="-arch=sm_86" -j4` (no `-DDEBUG`), warning-clean except the existing `eam_alloy.cu:48` null-dereference warning (also in the baseline build). Baseline binary: `git archive b64adf1f src` built in a scratch directory with the same command and flags (env `GPUMD_BASELINE_EXE`). Python: conda env `py312-gpumd`.
- Status: stage (a) and stage (b) implemented. Measured as below: AC-1 (against the `b64adf1f` baseline; the comparison with `bec_rev0` was NOT run), AC-2, AC-3, AC-4, AC-5, AC-6, AC-7, AC-8, and, after the independent reviews, AC-10 and AC-11. AC-3/4/5 numbers are stage (a) values (see the notes); after stage (b) they were re-confirmed only by the passing tests. AC-9 (traceability, full regression) is NOT done in this note; the three independent reviews have been done (section "Independent reviews").

## Inputs (read-only, `GPUMD-polymer-apps`; sha256 first 16 hex digits, checked by the tests)
| input | sha256 |
|---|---|
| M2c `nep.txt` (`model nep`) | e012e0c930ad9ab4 |
| s2 `nep_s2.txt` | 21d7a1b525ec6f8a |
| C all_s1 `nep.txt` | dc49ecbf27f77885 |
| C all_s2 `nep.txt` | 1777d5b36998dc2e |
| 248-atom `model.xyz` (`retest/jdecomp_amor/s2_sd301`) | 9c2cc1785cafaece |

Synthetic tests: VER-0032 `make_ct_model.py` (random-weight qnep2, Na/Cl, nt = 2), structures `thin_n12_L7.5` (small-box kernels) and `thick_n45_L14` (large-box kernels), `velocity 300 seed 7`. A run without `velocity` has random initial velocities and is not reproducible.

## Results
| AC | criterion | result |
|---|---|---|
| AC-1 | no `bec_model`: `d.xyz`, `dpdt.out`, `thermo.out` byte-identical to the `b64adf1f` baseline | small box: byte-identical in every run. Large box (5 steps, dt 0.5 fs, field, `compute_dpdt 1`, `dump_xyz ... bec`): a single run is not reproducible in 10-17 % of the runs for EITHER binary (24 runs: baseline 22 identical + 2 variants, candidate 20 identical + 4 variants; the common output has the same md5), so the test compares the most frequent output of 7 runs of each binary (found equal, 4 test sessions). The comparison with `/home/katouda/bin/GPUMD/bec_rev0/gpumd` was NOT run |
| AC-2 | `potential s2` + `bec_model s2` vs `potential s2`, 1e-6 relative | small box: 0 (byte-identical); large box: 3.8e-8 (stage a; `thermo.out` and `d.xyz` not byte-identical, `dpdt.out` byte-identical); see "Atomics noise" |
| AC-3 | Zbar of `dump_xyz ... bec` vs `nep` prediction 1 `bec_train.out` (first nine columns, same source `nep`; this compares two evaluations of the same model and kernels, so it confirms the wiring and the averaging, it is neither a validation nor a regression), per element `abs(Z-ref) <= 1e-5 max abs(ref) + 5e-6 abs(ref_i)` (second term: `%g` prints 6 digits) | M2c + all_s1: max abs(dZ)/max abs(Z) = 4.5e-6; all_s2: 3.3e-6; mean of both: 2.9e-6 (max abs(Z) about 2.0); stage a values |
| AC-4 | field force: `max abs(F(E)-F(0) - Zbar E)/max abs(Zbar E) <= 1e-5`; field-free run equals M2c alone | real models E = (0.01, -0.02, 0.015) V/A: 5.0e-15 (stage a; both sides read the same buffer with the same contraction, so this is a wiring check only). Field-free, 20 steps dt 0.5: `thermo.out`, forces, velocities byte-identical to M2c alone (stage a). Synthetic: both structures pass (value not recorded); `bec_model` leaves forces, positions, `thermo.out` byte-identical to `potential` alone in static runs |
| AC-5 | (index convention checked against the `compute_dpdt` kernel) `dpdt.out` vs `sum_k sum_c bec[k,3a+c] v_kc` from the dumped BEC and velocity, 1e-5 + 5e-6 (print) | real models, 10 steps: max over steps 1.2e-6 (stage a); synthetic: pass |
| AC-6 | see below | see below (only the E = 0.03 V/A rows have a meaningful sensitivity to the field coupling; E = 0.003 has a poor signal-to-noise ratio) |
| AC-7 | refusals name `bec_model` | 12 refusal tests plus 8 order cases pass: no file, before `potential`, repeated, unreadable file, non-`charge_transfer` model, type list mismatch (swapped), number of types mismatch, mismatch of the second model, non-periodic cell, after the first run, `multi_replica`, and (added after the reviews) after `minimize` (the minimizers call `Force::compute`, so `force_computed_` also refuses a `bec_model` after a minimization) |
| AC-8 | speed, report only | see below |
| AC-10 | (i) Zbar vs finite differences of Pbar (float64 host reference, DR-005 pair form); (ii) closed-loop work | see "AC-10 / AC-11 / M1" below; 8 tests pass |
| AC-11 | sum_k Zbar = 0, translation, lattice-vector shift, permutation | see below; 2 tests pass |

After stage (b) (BEC-only path, no D3 for the BEC models), `tests_pytest/test_bec_model.py` was run again: 30 passed (6 real-model slow tests included: AC-3 x3, AC-4, AC-5, AC-6 reduced), and `test_qnep_charge_transfer_field.py` + `test_qnep_charge_transfer_parse.py` 28 passed. The AC-3/4/5 numbers in the table above were NOT re-measured after stage (b); they are the stage (a) values (the tests passed with their gates). The stage (a) vs stage (b) BEC comparison:

| case | max relative BEC difference |
|---|---|
| synthetic, small box, static and 5 steps | 0 (byte-identical, forces too) |
| synthetic, large box, static | 0 |
| synthetic, large box, 5 steps | 5.2e-8 (1 BEC model), 5.4e-8 (2 models); forces 9.2e-9, 4.6e-9 |
| real models (M2c + C all_s1/all_s2), static | 1.2e-7 (forces 0) |
| real models, no field, 200 steps (identical trajectory) | 2.5e-7 (`thermo.out` byte-identical) |

## AC-6 energy balance (real models, 248 atoms, stage (a) measurement)
M2c + C all_s1/all_s2 + `dftd3 pbe 15 12 zero`, NVE from a 4 ps `nvt_bdp 300 300 200` equilibration (`dump_restart`), 2 ps, field direction (1, -0.5, 0.5)/norm. `R = dK + dU - W`, `W = integral of E . dM/dt dt` (trapezoid on `dpdt.out`; thermo.out KE, PE in eV; `dpdt.out` in e A/fs, E in V/A, so E . dM/dt is eV/fs). Residuals in eV.

| dt (fs) | field-free max abs(dK+dU) | abs(E) (V/A) | max abs(W) | max abs(R) | R at end | max abs(R) / max abs(W) |
|---|---|---|---|---|---|---|
| 0.5 | 1.69e-3 | 0.003 | 2.85e-3 | 1.75e-3 | 1.0e-4 | 0.61 |
| 0.5 | 1.69e-3 | 0.01 | 9.74e-3 | 1.75e-3 | 2.0e-4 | 0.18 |
| 0.5 | 1.69e-3 | 0.03 | 3.26e-2 | 1.81e-3 | 2.7e-4 | 0.055 |
| 0.25 | 6.0e-4 | 0.003 | 2.88e-3 | 5.97e-4 | 1.7e-4 | 0.21 |
| 0.25 | 6.0e-4 | 0.01 | 9.68e-3 | 6.02e-4 | 1.9e-4 | 0.062 |
| 0.25 | 6.0e-4 | 0.03 | 3.24e-2 | 5.72e-4 | 1.7e-4 | 0.018 |

- max abs(R) equals the field-free fluctuation within 5 %; halving dt reduces it from 1.75e-3 to 6.0e-4 (factor 0.34). max abs(R(E)-R(0)) is 1.4e-4 .. 4.8e-4, but includes the divergence of the two trajectories. The trapezoid W and the rectangle sum of the `P` columns of `dpdt.out` differ at the end by 1e-6 .. 1.2e-4 eV.
- Reduced version in the tests (`test_ac6_energy_balance_reduced`, 0.5 ps, abs(E) = 0.01): dt 0.5: field-free 1.7e-3, max abs(W) 5.6e-3, max abs(R) 1.76e-3; dt 0.25: 4.4e-4, 5.6e-3, 4.3e-4.
- Reading: with a force model that is not the model of the BEC, the field force Zbar E is conservative with respect to Pbar (AC-10), `K + U_force - E . Pbar` is the consistent Hamiltonian for a constant field. Limit: `add_efield` (`F_alpha = sum_beta bec[3 beta + alpha] E_beta`) and `compute_dpdt` (`dM_a/dt = sum_c bec[3a + c] v_c`) use the same contraction, so `sum_k F_k . v_k = E . dM/dt` holds algebraically for ANY Zbar. AC-6 therefore verifies the time integration and the consistency of the force and current outputs. It does NOT verify that Zbar is a gradient (conservative field force); that is measured separately by AC-10 (finite differences and closed-loop work of the mean Zbar).

## AC-8 speed (stage report only; 248 atoms, dt 0.5 fs, NVE, `dftd3 pbe 15 12 zero`, 500/5500-step difference, 3 repetitions, idle GPU)
| condition | stage (a) ns/day | stage (b) ns/day (median, min-max) |
|---|---|---|
| 1. `potential s2` + field + `compute_dpdt` | 22.64 | 22.56 (22.25-22.65) |
| 2. M2c alone with D3 / without D3 (reference) | 35.95 / 48.70 | not re-measured |
| 3. M2c + `bec_model` all_s1 all_s2 + D3 + field + dpdt | 8.58 | 13.39 (13.31-13.40) |
| 4. as 3 with one `bec_model` | 13.59 | 19.24 (19.23-19.29) |
| 5. as 3 without the `dftd3` line | 10.65 | not re-measured |
| 6. as 3 without field and dpdt | 8.57 | not re-measured (the BEC models run at every step) |

- Condition 3 / condition 1: 0.38 (stage a), 0.59 (stage b). Added cost per BEC model: 1.85 ms/step (a), 1.0 ms/step (b).
- nsys kernel time, condition 3, 1000 steps (ms/step): stage a total 4.97: M2c NEP 0.89, M2c D3 0.30, BEC models NEP_Charge 2.97 (descriptor 0.76, `ct_find_bec_A` 0.43 + 0.27, `find_force` 0.46 + 0.30, `ct_find_Dt_and_pair_force` 0.23, neighbors 0.22, `ct_find_bec_B` 0.16, `ct_find_charge` 0.13), BEC models PPPM 0.17, BEC models D3 0.60. Stage b total 3.22, of which the BEC models 2.00 (descriptor 0.77, `ct_find_bec_A` 0.43 + 0.27, neighbors 0.23, `ct_find_bec_B` 0.17, `ct_find_charge` 0.14, `scale_bec` 0.005), M2c D3 about 0.30.
- Stage (b) was predicted to give about 12 ns/day; the measured 13.4 is faster because `ct_find_Dt_and_pair_force` (0.23 ms) is also skipped (the BEC kernels do not read `Dt`).

## Atomics noise (large box, dynamic runs)
The BEC kernels `ct_find_bec_A_*` use float `atomicAdd`. Same input repeated: byte-identical results; but a change of the launch history changes the last bits: `potential s2` alone vs `potential s2` + `bec_model s2` in the large box: BEC 3.8e-8, forces 4.6e-9 (relative to the maximum). Diagnosis (2026-12-22): allocating the BEC model without computing it gives byte-identical results to the single model run (no state sharing, no allocation effect); computing the BEC model but using the main model BEC for the field still differs by 5.7e-9 (forces) / 3.7e-8 (BEC); adding only `dump_restart 1` (no second model) to a plain run gives 4.5e-9 / 3.7e-8. So the difference is the atomicAdd order set by the launch history, not shared state; no fix needed. The code reading found no shared mutable state except the log counter `static int num_calls` in `nep_charge.cu` (neighbor.out only).

## Findings and decisions (for the human; DR-012 text NOT edited)
- Proposed R3/R8 wording (approved in the coordinator session on 2026-12-22, to be entered into DR-012 by the parent): a `bec_model` model computes only its BEC and does not read the `dftd3`/`dftd2` lines (D3 acts on the `potential` model only); stage (b) is implemented as a BEC-only mode of `NEP_Charge` (descriptor, `ct_find_charge`, `ct_find_bec_*`).
- Proposed AC-6 wording (approved): the energy balance checks time integration and the consistency of force and current outputs, not the conservative property of Zbar.
- Proposed AC-1 note (NOT yet approved): in large-box dynamic runs byte identity can be lost to the atomicAdd noise above (1e-8 .. 1e-7) when the launch history differs; same input repeated is byte-identical.
- Other `run.in` scanning by `NEP_Charge` (checked): `kspace` and `need_bec` scans are harmless; PPPM initialisation (including the per-atom virial scan) and `dftd3`/`dftd2` are now skipped for BEC models.

## Not verified / limits
- Not done here: `specs/traceability.yaml` (updated by the parent), `run_regression.py --suite full`, comparison with `bec_rev0`.
- `bec_model` files are not compacted: a `potential` reduced to the active species is refused when the `bec_model` file has more species (type list mismatch).
- For a non-NEP `potential` the type list is compared with the atomic symbols of `model.xyz`, not with a header.
- PIMD (the BEC models would run for every bead) not examined; HIP not built or tested; the `GPUMD_WPE_ENABLED` build (where `bec_model` is refused by an unconditional error) was not compiled (unverified).
- The branch that refuses a type check when `model.xyz` atom symbols are unavailable (`cpu_atom_symbol` size differs) cannot be reached through the input files and has no test.
- clang-format 19 is not installed; only 16.0.3 was available and only touched lines were formatted.
- AC-3/4/5 not re-measured after stage (b) (the tests pass; values above are stage (a)). AC-8 conditions 2, 5 and 6 not re-measured after stage (b).

## AC-10 / AC-11 / M1 (added after the reviews, 2026-12-22; synthetic models, force model seed 1, BEC models seeds 2 and 3)
Tests: `test_ac10_zbar_is_gradient_of_mean_polarization` (2 structures x M = 2, 1), `test_ac10_closed_loop_work_vanishes` (same grid), `test_ac11_invariances_of_mean_zbar` (2 structures), `test_m1_box_change_across_small_large_switch` (dt = 0 and 0.5), `test_bec_model_after_a_bec_action_is_refused_with_a_hint` (8 cases), `test_refuse_after_minimize`.

| check | gate and its basis | measured |
|---|---|---|
| AC-10 (i) FD of Pbar = (1/M) sum_m sqrt(eps_m) P_m (float64 host pair form, h from the twin model without `charge_transfer`; separate code path from the GPU BEC kernels, but h is a float32 GPU network output as in DR-005), delta 0.02 A, 3 atoms x 9 components | max abs 1e-3 e and rms relative 1e-2 (DR-005 A1: float32 h noise about 2e-4 e and FD truncation at 0.02 A) | M = 2: thin max abs 4.3e-4, rms 1.65e-4 (rms Z 0.37); thick max abs 4.4e-5, rms 1.5e-5 (rms Z 0.064). M = 1: thin 4.6e-4 / 1.8e-4; thick 1.1e-4 / 3.3e-5 |
| AC-10 (ii) closed loop r_k(theta) = r_k + A (cos - 1) + B sin (0.15 A, 24 points), per-component loop integral of Zbar and work of the applied field force F(E) - F(0), E = (0.3, -0.2, 0.5) | I/S <= 3e-3 (as `test_qnep_charge_transfer_field.py`: float32 BEC noise and quadrature of 24 points), S = loop integral of the absolute integrand; non-vacuity: the transposed contraction (not a gradient) >= 5e-2 | max I/S: thin M=2 2.3e-3, thick M=2 1.4e-3, thin M=1 4.6e-4, thick M=1 4.2e-4; applied-force work / scale 6.9e-4, 8.5e-4, 9.9e-5, 3.7e-4; transposed 0.29, 0.075, 0.26, 0.12. The M = 2 thin value is within a factor 1.3 of the gate |
| AC-11 sum_k Zbar (2 models) | abs 1e-5 e per component (float32 values of 0.1-1 e, 45 atoms, random-walk estimate about 4e-7, atomicAdd order noise) | thin 3.95e-7 (max abs Z 0.96), thick 1.96e-7 (0.55) |
| AC-11 rigid translation, lattice-vector shift of atoms, permutation of the atom order (potential and bec_model permuted together; force with the field applied also permuted) | abs 1e-5 e for Zbar; force 1e-4 relative to the maximum | translation 9.5e-7 / 2.4e-7, shift 0 / 0, permutation Zbar 1.8e-7 / 1.8e-7, permuted force 4.0e-7 / 6.3e-7 (thin / thick). The common atom order of the force model and the bec_model models is confirmed (DES-0008 section 5) |
| M1 box change L = 13.5 -> 11.5 A (limit 12.5 A: large-box kernels then small-box kernels), two consecutive `deform` runs with the actions re-declared, `potential s2` + `bec_model s2` vs `potential s2` | dt = 0 (atoms fixed, same geometry): all 400 frames <= 1e-6 | dt = 0: frames 0-4 1.2e-7, all frames 2.4e-7; the plain run against a rerun of itself: 1.4e-7 (noise floor). dt = 0.5 (NVE, field): frames 0-4 1.2e-7, growing with the chaotic divergence of the trajectories to 2.0e-6 (positions 1.5e-8 apart at the end), the plain rerun floor is 2.4e-6, so only frames 0-4 are gated |
| M1 byte identity of a rerun | requested as a judgement | NOT found: with this deform case two runs of the same input differ also for `potential s2` alone and for the `b64adf1f` baseline (bec up to 1.5e-7, forces 1.8e-8 at dt = 0); not required by the test |

Hint for ordering: a `bec_model` line after `add_efield ... bec`, `compute_dpdt`, `dump_xyz ... bec`, or (for a qNEP potential) `add_efield` without mode is now refused with "bec_model must appear before the actions that use the BEC" for qNEP and plain NEP potentials alike. Run inputs without `bec_model` are not scanned for this, so the existing messages (including `Cannot use bec for non-qNEP models`) are unchanged.

## Independent reviews (numerical-gpu, physics-dielectric, api-compat) and handling
The review reports themselves were not given to the implementing agent; the list below contains only the findings that were passed on in the dispatch of the rework, so it may be incomplete.

| finding | severity (as passed on) | handling |
|---|---|---|
| M1: small-box <-> large-box switch with a `bec_model` model of the same weights in a box-changing run was not tested | numerical | test added (above); with fixed geometry the bec agrees to 2.4e-7; with dynamics the trajectories separate (chaotic amplification of 1e-7-level noise) |
| Missing physics checks: Zbar = gradient of Pbar, closed-loop work, sum_k Zbar = 0, translation / image / permutation invariance | physics | AC-10 and AC-11 added by the human and implemented (above) |
| Statement that the field force is "not a quantity of the potential energy" | MINOR (physics) | `doc/theory/qnep_charge_transfer.rst` rewritten: for a constant field `K + U_force - E . Pbar` is a consistent Hamiltonian; for a time-dependent field the work is measured as the integral of E . dPbar/dt and a thermostat is needed |
| Order of `bec_model` against actions that use the BEC gave different errors for qNEP / non-qNEP `potential` | API | one scan at the start of `Run` (`Force::check_bec_model_order`, only when run.in contains `bec_model`) gives the same hint for both |
| Type-list check silently skipped when `cpu_atom_symbol` has the wrong size | API | now an input error naming `bec_model` (unreachable through inputs, no test) |
| Documentation said `kspace` is ignored although `check_ewald_pppm` validates the line | API | documentation corrected (the format is checked, no Ewald/PPPM is computed); implementation unchanged |
| Documentation items: units, position constraint, mixed sqrt(eps) mean, current without boundary-crossing transport, field term not in the virial (NVE/NVT only), per-step cost of the BEC models, duplicated BEC of a qNEP main model, `neighbor.out` step counter | MINOR | added to `bec_model.rst` |
| `force_computed_` after `minimize`, `GPUMD_WPE_ENABLED` build | open questions | `minimize` then `bec_model` is refused as intended (test); the WPE build was not compiled (unverified) |

## Later optimisation candidates (not done)
Skip the BEC models on steps that no consumer needs (`compute_dpdt` / `dump_*` intervals; `add_efield bec` needs every step); omit the averaging copy for M = 1; avoid the duplicated BEC computation of a qNEP main model when `bec_model` is given; separate the shared `num_calls` counter that writes `neighbor.out` (it counts force calls of all qNEP instances).
