# VER-0044: DR-010 stage 2 (`lambda_dz`), verification and regression (NOT validation)

- Date: 2026-12-09. Requirement / design: DR-010 (R2-R6, AC-1..AC-6), DES-0006 section 3, ADR-0010 (decision 4). Code: branch `dr010-bec-pair-loss` on develop `0d07d93a`. RTX A6000 (sm_86), CUDA 12.3, all builds `-DDEBUG`.
- Decisions (human, 2026-12-09): new marks `bec_pair=<id>` / `bec_pair_sign=+|-` with a new class `BecDifference` (`energy_difference.cu` unchanged), `lambda_d` + `lambda_dz` refused, no relative-error variant, pair ids must be unique (replicated pairs get distinct ids).

| check | result |
|---|---|
| Byte identity without the keywords (candidate `nep` vs unmodified `0d07d93a` `nep`, same flags; `loss.out`, `nep.txt`; 100 generations, population 20, seed 5; synthetic BEC data) for qnep1, qnep2, charge_vdw 1, qnep2 + `charge_transfer 3.0` | identical in all four |
| Same with `lambda_z_dev 1` only (stage 1 unchanged) | identical in all four |
| `lambda_dz 0` vs absent keyword | identical (`test_default_has_no_new_columns`) |
| Loss column vs independent float64 numpy reference (from `bec_train.out`/`bec_test.out` of a prediction run) | relative 6e-7 .. 2.4e-6 over four models, train and test (tolerance rtol 1e-5 + atol 1e-5 = 5-digit printout) |
| `tests_pytest/test_nep_bec_pair_loss.py` | 38 passed (hand value 1/6, pair orientation, ASR shift invariance, batch splitting with `batch 2`/`batch 4`, 20+ refusals, unpaired structures) |
| Focused set: the new file + `test_nep_bec_loss_terms.py`, `test_nep_charge_transfer_train.py`, `test_qnep_charge_transfer_parse.py`, `_bec.py`, `test_flexible_zbl_charge_guard.py` (`-m "not slow"`) | 120 passed, 0 failed |
| `compute-sanitizer --tool racecheck` (charge_mode 2, `lambda_dz 40`, batch 4, population 10, generation 2) | 0 hazards |
| `run_regression.py --suite full`, baseline = stage-1 build (`dr010-wt`, source of `0d07d93a`), candidate = this branch, both `-DDEBUG` | 257 passed, 0 failed; relations 25/25 |

## Independent reviews (2026-12-09)
- Numerical review: no BLOCKER, no MAJOR. Checked: pair kernel indexing, double-precision ASR means and sums, `__syncthreads`, reduction convention identical to `get_rmse_bec`, grouping (a faithful copy of `energy_difference.cu`), validation, fitness indexing in both models, default path unchanged. MINOR: a batch without a pair gives `rmse_dz_train = 0` (documented in `lambda_dz.rst`); the mean loop is serial per thread (cost only for large structures); the batch-split test is weak (subset check); multi-device is untested.
- API review: no BLOCKER, no MAJOR. MINOR: contributor line added to `nep_charge_reader.cu`; documentation sentence that `rmse_dz_train` covers the reported training batch (added to `lambda_dz.rst`, `loss_out.rst`); a batch can exceed `batch_size` (warning only, as in the `ediff.in` code).

## Not verified
AC-1 with the requester's real data (R6-3, `bec_rev0`); multi-GPU (DR-010 AC-5 pair split across devices); HIP; clang-format 19 (local 16.0.3, hand-formatted); `total` containing the `lambda_dz` term is not asserted by a test; batches with no pairs and mixed unpaired/paired structures in more than two batches are not tested.
