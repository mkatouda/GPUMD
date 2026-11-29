# VER-0042: merge of upstream/master a0555f0d (D3(0) PR #1935 and 211 other commits) into the fork develop (0f211a1d)

- Status: verified 2026-11-29 on RTX A6000 (sm_86), CUDA 12.3, `make CUDA_ARCH="-arch=sm_86 -DDEBUG"` for both baseline and candidate. Type: regression + build + focused tests. Requirements: DR-001, DR-003, DR-006 (kept), DR-007, DR-008, DR-009 (kept), ADR-0009.
- Merge: upstream a0555f0d (212 commits since 3a62eb7c, including upstream's D3(0), PR #1935) into develop 0f211a1d on branch `merge-upstream-20261129`. Baseline = develop 0f211a1d (separate worktree, same flags); md5 of baseline/candidate binaries are in `regression_summary.md`'s neighbours (gpumd 293914709736bd557768b59f37a685e1 / 89e7d198cd5785c18e5e569f4e5b5d7e).

## What was resolved (17 conflicts)
- dftd3: the fork's optimized kernels (DR-001, DR-006, ADR-0008) are kept; D3(0) follows upstream (ADR-0009): upstream's table file (identical to the fork's: R0 4465 values and 48 functionals compared entry by entry), `d3_pair<zero_damping>` / `d3_zero_pair`, `template<int num_sub, bool zero_damping>` force kernels, single-precision CN for zero damping (the fork's double-precision small-box CN path removed), upstream's `nep.cu` and `DFTD3::initialize()` validation, private `check_elements()`, upstream's manual text. `NEP_Charge` keeps accepting the optional damping token (the manual note that qNEP charge models accept only BJ was wrong and is removed).
- qNEP charge, nep_io, nep_model_file_charge, zbl.rst, converter: both sides kept (DR-005, DR-007). ensemble_bdp/npt_scr: DR-009 `seed` kept. measure.cu: DR-008 `check_stability` kept. `tools/Miscellaneous/README.md`: upstream's deletion accepted.

## Gates
| gate | result |
|---|---|
| build (gpumd, nep, tb) | warning-clean except upstream's `eam_alloy.cu:48` (null dereference) |
| `run_regression.py --suite full` (baseline develop -> merge) | 256 passed, 1 failed, relations 25/25; the failure (`replicate_after_run`) is a stdout text change by upstream (typo fix `yz` -> `yx`); no known non-deterministic case failed this time |
| `pytest -m "not slow"` (calorine 71cc2c65 source, GPU partly shared with another job during the run) | 1575 passed, 10 failed, 642 skipped; 7 failures = known `compute_msd`; 3 = `test_dftd3_zero.py` (graphite virial bound, two error wordings), fixed by the test update below; `test_dftd3_zero.py` afterwards 85 passed |
| D3 numerics (merged binary) | BJ vs frozen pre-change output: energy 6e-10 .. 2.7e-8 relative, force <= 4.7e-8 eV/A, virial <= 8.0e-8 relative (<= 5.2e-7 eV): as in ADR-0008. Zero vs simple-dftd3 (20 cases): energy 3.3e-8 .. 8.6e-7 relative, force <= 5.9e-7 eV/A, virial <= 2.13e-6 relative; `pbe:graphite` 9.53e-6 eV (PR #1935: 1.007e-5 eV) |

## Test update (human decision 2026-11-29, ADR-0009)
`test_dftd3_zero.py`: the error wording check follows upstream (`does not support the functional`); `pbe:graphite` virial bound 1.5e-5 eV (`ACCEPTED_VIRIAL_BOUND`), all other bounds unchanged.

## Not verified
HIP builds; pytest was not run against the baseline (the 3 D3 failures are explained by the single-precision CN change, matching the PR #1935 measurement); performance of the merged D3 kernels was not re-measured (DR-003 AC-6, DR-001 AC-4): to do with the DR-001 benchmark.
