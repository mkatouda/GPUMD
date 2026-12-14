# DES-0007: output of the explicit and descriptor BEC terms (design for DR-011)

- Status: **Approved 2026-12-14** with DR-011 / ADR-0011. Facts below were read from `1948234b` (`NEP_Charge::compute_bec`, `ct_find_bec_B`, `ct_find_bec_A_radial/angular`, `scale_nep_bec`, `write_nep_charge_predictions`).

## 1. Existing structure
`NEP_Charge::compute_bec` (charge_transfer branch): `ct_find_bec_B` writes (not adds) all nine components of `charge_dataset.bec` (Term B = explicit term), then `ct_find_bec_A_radial` and `ct_find_bec_A_angular` add Term A atomically; then `scale_nep_bec` multiplies by `sqrt_epsilon_inf`. `bec_train.out` / `bec_test.out` are written from `charge_dataset.bec_cpu` by `write_nep_charge_predictions`.

## 2. Change
- `NEP_Charge_Parameters`: member `output_bec_terms` (default 0), parser `parse_output_bec_terms` (value 0/1, once, count checked), a line in the parameter echo when 1.
- `NEP_Charge::` validation (after `para.read`): the keyword requires `prediction == 1`, `rc_phi > 0` (charge_transfer), and `has_bec`; the vdw variant cannot have `charge_transfer` (existing error), so it needs only the generic "unsupported keyword" error there. Reject with `PRINT_INPUT_ERROR` naming the keyword.
- `NEP_Charge_Dataset`: `GPU_Vector<float> bec_exp` and `std::vector<float> bec_exp_cpu`, allocated only when the keyword is on.
- `compute_bec`: when on, right after `ct_find_bec_B`, a device-to-device copy of the `N*9` floats of `bec` into `bec_exp`; after `scale_nep_bec` on `bec`, a second call on `bec_exp` (the same kernel `scale_bec` with a different pointer; a small overload of `scale_nep_bec` taking the buffer). The A kernels, the total and its summation order are unchanged.
- `copy_nep_charge_predictions`: also copies `bec_exp` to host when on.
- `write_nep_charge_predictions`: when on, opens the four files and writes, per atom, the nine values of `bec_exp_cpu` and of `bec_cpu - bec_exp_cpu` (descriptor term) with `%.8g` (decision 2026-12-14; `bec_train.out` stays `%g`), same atom and structure order as `update_bec`.
- No kernel is added; no change in `nep_charge_vdw` (charge_transfer is refused there), `gpumd`, or the replica copies.

## 3. Properties used in the tests
- Both terms are invariant under a rigid translation (`V_a` depends on differences, `h_a` on descriptors), so `sum_k Z_k = 0` per structure for each term, up to float rounding.
- `Z^exp` is the gradient of `P` with `h` frozen (numpy reference by finite differences, float64); `Z^des = Z - Z^exp`.

## 4. Files to change
`src/main_nep/common/nep_charge_parameters.{cu,cuh}`, `common/nep_charge_dataset.{cu,cuh}`, `common/nep_long_range.{cu,cuh}` (scale overload), `nep_charge/nep_charge.{cu,cuh}`; `doc/nep/input_parameters/output_bec_terms.rst` (+ index), `doc/nep/output_files/` (new files), `doc/theory/qnep_charge_transfer.rst`; `tests_pytest/test_nep_bec_terms.py`; `specs/traceability.yaml`, `specs/verification/VER-0045-nep-bec-term-output/`.

## 5. Verification plan (cheapest first)
1. Synthetic prediction run (2 structures, few atoms, charge_transfer model): `exp + des == bec`, `sum_k = 0` per term, FD reference of `Z^exp` (hours not needed; seconds).
2. Byte identity of the existing outputs with and without the keyword, and against a `1948234b` baseline `nep` (`-DDEBUG`).
3. The requester's R6-3 ctrl s1 model on their 49 + 20 structures (AC-2), if the inputs are available on this machine.
4. Refusal tests, docs, `--suite full`, independent reviews.
