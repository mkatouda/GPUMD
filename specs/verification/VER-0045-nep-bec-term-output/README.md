# VER-0045: DR-011 (`output_bec_terms`), verification (NOT validation)

- Date: 2026-12-14. Requirement / design: DR-011 (R1-R6, AC-1..AC-6), DES-0007, ADR-0011. Code: branch `dr011-bec-term-output` on develop `1948234b`. RTX A6000 (sm_86), CUDA 12.3. Byte-identity builds `-DDEBUG` (baseline = `git archive 1948234b src`, same flags); the pytest file ran with a release build (default flags, warning-clean).
- Status: AC-1 (synthetic part), AC-3, AC-4, AC-5 done; AC-2: 1e-6 absolute not met against `bec_train.out` (its own `%g` rounding, max 5.1e-6); see the decision below. AC-6 reviews and `--suite full` are for the parent.

## Results
| check | result |
|---|---|
| Synthetic prediction (VER-0032/0035 random-weight qnep2 model, nt = 2, structures n12 L7.5 and n45 L14): `bec_exp + bec_des` vs `bec_train.out` | within the 6-digit print bound (5e-6 x (abs of the three numbers)); the numbers have max abs 1.0 |
| Sum over atoms of each term per structure (floats) | max abs 3.3e-6 e (gate 1e-5) for both terms |
| `Z^exp` vs float64 central FD (delta 0.002 A) of P with h frozen (`ct_bec_fd.q_and_P`), 17 atoms, 9 components | max abs 2.9e-6 e (gate 2e-5; the 6-digit print) |
| `Z^des` vs [FD of the full pipeline, h from a float32 prediction run of the same weights without `charge_transfer`, steps 0.02/0.04 A, Richardson] minus the explicit FD | max abs 1.9e-4 e (gate 5e-4; limited by the float32 noise of h; DR-005 A1 gate 1e-3). With a plain 0.02 A step the same number is 1.0e-3 (FD truncation); explicit FD at 0.02 A deviates by 2.2e-4 for the same reason |
| Byte identity, 8 repeated runs each (baseline `1948234b`, candidate off, candidate on), synthetic case | `charge`, `energy`, `virial`, `stress` byte-identical for all three; `bec_train.out` and `force_train.out` are NOT reproducible even for the baseline binary (4 distinct `bec_train.out` hashes in 8 baseline runs, atomics of Term A / forces on this GPU, differences of 1e-7 in the printed digit); the hash sets of off and on overlap with the baseline's. `bec_exp_train.out` is byte-identical in 6 repeated runs (Term B kernel has no atomics) |
| Refusals (error text names `output_bec_terms`): no prediction, no BEC labels, model without `charge_transfer`, value 2, text, no value, two values, repeated | 8/8 in `test_nep_bec_terms.py` |
| Real data: R6-3 ctrl s1 (`nep.txt` md5 a2ac6f4df095, `bec_rev0/stage_rv6/N50_add5000_ctrl_s1`), `-DDEBUG` candidate, `prediction 1`, `output_bec_terms 1`; the 20 test structures run as a second prediction with `test.xyz` as `train.xyz` (prediction mode writes no test files) | train 127194 atoms, test 53499 atoms; max abs `exp + des - bec` = 1.0e-5 with the first `%g` format (superseded by the `%.8g` table below); max abs terms 1.9 (exp), 2.6 (des), 2.7 (bec) |
| Real data: existing outputs, baseline / off / on (`-DDEBUG`, one run each) | `charge`, `energy`, `virial`, `stress` byte-identical; `bec_train.out` max diff 1.0e-5 between any two (same as baseline vs `bec_rev0` release files, 1.0e-5, i.e. print precision at |Z| in 1..3), `force_train.out` differs between all three (non-reproducible baseline, see above) |
| `tests_pytest/test_nep_bec_terms.py` (release build) | 14 passed (3 repeated runs; the byte-identity test compares `bec`/`force` with a noise bound because the baseline itself is not reproducible) |

## Finding (SPEC_CONFLICT) and human decision
R3 first fixed `%g` for the new files and AC-2 required `exp + des == bec` to 1e-6 absolute; for |Z| > 1 one `%g` unit is 1e-5 (measured 1.0e-5 on the real data). Human decision 2026-12-14: option (b), the four new files are printed with `%.8g`; `bec_train.out`/`bec_test.out` keep `%g`. Re-measured after the change (`-DDEBUG` candidate, `nep` release build for pytest):

| check | result |
|---|---|
| AC-2, real data, `exp + des - bec_train.out` | train 127194 atoms: max abs 5.08e-6 (was 1.0e-5), 5.8 % of numbers above 1e-6, 0.016 % above 5e-6; test 53499 atoms: max 5.09e-6, 6.1 % above 1e-6. All within 5e-6 x |bec| + 1e-7 (0 violations) |
| AC-2, synthetic | max 4.7e-6 |
| Reading | The original 1e-6 absolute gate is still NOT met against `bec_train.out`: the remaining difference is the 6-digit rounding of `bec_train.out` itself (unchanged by decision), not of the terms. The terms are exact to 8 digits; no tolerance was loosened, the test bound is 5e-6 x |bec| + 1e-7. A strict 1e-6 check needs `bec_train.out` printed with more digits (not asked for) |
| `Z^exp` FD check after the change | 2.6e-6 e (float32 kernel vs float64 FD; unchanged), `Z^des` 1.9e-4 e |
| Related quick tests after the change (release `nep`/`gpumd`): `test_nep_bec_terms`, `test_nep_bec_loss_terms`, `test_nep_bec_pair_loss`, `test_qnep_charge_transfer_bec`, `test_nep_charge_transfer_train` | 106 passed, 0 failed |

## Independent review findings and fixes (2026-12-14)
- API review MAJOR: `qnep3_vdw` accepted `output_bec_terms 1` silently. Fixed: `NEP_Charge_VDW::prepare_data` now stops with an input error naming the keyword. Tests: `test_refused_for_charge_vdw_model` (tiny trained qnep3_vdw model, then prediction with the keyword) and `test_unknown_keyword_for_other_models` (`nep`, `nep_vdw`, `nep_spin` give "output_bec_terms is not supported by this model"; all pass).
- Minor: contributor line added to `nep_long_range.cu`; the FD test asserts `|sqrt_eps - 1| > 0.01` (the synthetic model has 1.077, so the scaling is exercised); `test_terms_add_up_to_total` is commented as a print-consistency check only (correctness is in the FD tests).

## Regression and AC-2 amendment (parent, 2026-12-14)
- AC-2 was amended by the human on 2026-12-14 to the print-rounding bound `|exp + des - bec| <= 5e-6*|bec| + 1e-7` (see DR-011); the measured data above satisfy it (0 violations on the real data).
- `run_regression.py --suite full`, baseline = develop `1948234b`, candidate = this worktree (after the review fixes), both `-DDEBUG`, sm_86, CUDA 12.3, one GPU: 256 passed, 1 failed, relations 25/25. The failure is `qnep_pppm_future_bec` (`bec.xyz` field 22727, abs 4.0e-5 vs atol 1e-5, rel 3.3e-6), the qNEP PPPM float noise already recorded for this case (VER-0038, VER-0043); no `gpumd` source is changed by this task. All `train_*` cases passed.
- Independent reviews: numerical (no BLOCKER/MAJOR), API (one MAJOR, fixed above).

## Not verified
HIP; multi-GPU; compute-sanitizer racecheck was not run (no new kernel); compute-sanitizer racecheck (no new kernel; the `scale_bec` kernel is re-used); clang-format 19 (16.0.3 only: the changed files give no diff); test files for a prediction run (prediction mode writes none); `nep_charge_vdw` (charge_transfer is refused there).
