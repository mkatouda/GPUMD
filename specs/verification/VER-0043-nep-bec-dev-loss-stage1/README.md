# VER-0043: DR-010 stage 1 (`lambda_z_dev`), verification and regression (NOT validation)

- Date: 2026-12-09. Requirement / design: DR-010 (R1, R3-R5, AC-1..AC-4), DES-0006, ADR-0010. Code: branch `dr010-bec-dev-loss` on develop `e5deccb0`. RTX A6000 (sm_86), CUDA 12.3, all builds `-DDEBUG`.
- Stage 2 (`lambda_dz`) is not implemented.

| check | result |
|---|---|
| Byte identity without the keyword (candidate `nep` vs unmodified `e5deccb0` `nep`, same flags): `loss.out`, `nep.txt`, 100 generations, population 20, seed 5, synthetic BEC data (6-7 atoms, 2 elements, one single-atom element), qnep1, qnep2, charge_vdw 1, qnep2 + `charge_transfer 3.0` (re-checked after the review fixes) | identical in all four |
| Loss column vs independent float64 numpy reference (from `bec_{train,test}.out`), weights 0.7 and 3, four models | within rel 1e-5 + abs 1e-5 (the 5-digit printout); about 1e-6 relative where measured |
| `tests_pytest/test_nep_bec_loss_terms.py` | 21 passed (includes 7 refusals: no value, two values, negative, text, nan, no BEC labels, other model) |
| Quick related tests (`test_nep_charge_transfer_train`, `test_qnep_charge_transfer_parse`, `_bec`, `test_flexible_zbl_charge_guard`) with the new test | 81 passed (before the review fixes) |
| `run_regression.py --suite full`, baseline = merge build abce7d8d (`src` identical to `e5deccb0`), candidate = this branch (before the review fixes, which touch only the keyword-on kernel and parsing) | 256 passed, 1 failed (`qnep_pppm_future_bec`: `bec.xyz` field 13, abs 1.17e-5 vs atol 1e-5, rel 9.6e-7; qNEP PPPM float noise already recorded for this case, VER-0038; `gpumd` sources are unchanged); relations 25/25; all 23 `train_*` cases passed |
| `compute-sanitizer --tool racecheck`, `lambda_z_dev 1`, 2 generations | 0 hazards |

## Independent reviews (2026-12-09)
- Numerical review: BLOCKER, a missing `__syncthreads()` between the count loop and the mean loop of `gpu_sum_bec_dev_error` (shared-memory race); fixed. MINOR: `Zdev-Train` header wider than its column (renamed `Zd-Train`/`Zd-Test`), the no-BEC-label check also fired in prediction mode (now only when `prediction == 0`), `nan` passed the validation (now rejected, test added).
- API review: no BLOCKER/MAJOR. MINOR: declaration format of `open_loss_file` (fixed by hand; clang-format 19 not available locally, 16.0.3 only), contributor line added to `nep_charge_dataset.cu`.

## Not verified
AC-1 with the requester's real data (R6-3 ctrl s1, `bec_rev0`); HIP; multi-GPU; clang-format 19; BEC present in train but absent in test (expected to behave like `fitness_bec`). Stage 2 and the DR-010 AC-5.
