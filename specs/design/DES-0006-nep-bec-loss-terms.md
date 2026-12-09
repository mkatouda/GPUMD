# DES-0006: BEC deviation and pair-difference loss terms (design for DR-010)

- Status: **Approved 2026-12-09.** Code read at `e5deccb0`; items marked [CHECK] are to be confirmed before use.

## 1. Existing code (read)
- `common/nep_charge_dataset.cu`: `gpu_sum_bec_error` gives per structure the sum over atoms and 9 components of (Z_pred - Z_ref)^2 (float, one block per structure); `get_rmse_bec` adds `error/Na` over structures with `has_bec`, counts 9 per structure, per slice t (`has_type`, last slice = all) and takes sqrt(sum/count).
- BEC arrays: `bec` (device, layout `[n + N*d]`, d = 0..8), `bec_ref_gpu`, `has_bec`, `Na`, `Na_sum`, `has_type`.
- `nep_charge/nep_charge.cu` `evaluate()`: `fitness_bec[first+device + t*population] = lambda_z * rmse_bec[t]`; the same block in `nep_charge_vdw/nep_charge_vdw.cu` [CHECK identical]. `accumulate_fitness` adds `fitness_bec`. Header `print_nep_charge_header`, report `report_error`, `open_loss_file`.
- Parameters: `NEP_Charge_Parameters` (`lambda_z`, `parse_lambda_z`); the reader `NEP_Charge_Reader::read_structure` reads `bec` from the properties column.

## 2. Stage 1: deviation (`lambda_z_dev`)
Per structure c (has_bec) and element t with N_ct >= 2 atoms: mean_pred(t,d) and mean_ref(t,d) over the atoms of type t; dev error E_c = sum over eligible atoms i and components d of ((Zp_id - mean_pred) - (Zr_id - mean_ref))^2. Reduce like `get_rmse_bec`: add E_c/Na_c per slice, count 9 per structure, sqrt. Single-atom elements add 0 (their deviation is identically 0), the denominator Na_c is unchanged, so the convention equals `get_rmse_bec`.
Kernel: one block per structure; the per-element means need a pass over the atoms (shared memory arrays of size num_types x 9, or two kernels: means then errors). Reference means are computed once on the host in float64 at dataset preparation and stored with the reference.
New members: `bec_dev_ref` (or recompute), `get_rmse_bec_dev`; fitness `fitness_bec_dev`; parameter `lambda_z_dev`, parse function; header and `report_error` columns only when active (ADR-0010).
Precision: float accumulation as the existing kernels; the numpy reference is float64 (AC-2 relative 1e-5).

## 3. Stage 2: pair difference (`lambda_dz`)
ΔZ = [Z~(+) - Z~(-)]/2, Z~ = Z - sum_j Z_j / N per component. Both structures must have the same atom count and atom order; check at read time.
Marking: DECIDED 2026-12-09, option (b) below, no refactoring of `energy_difference.cu`, no relative variant, `lambda_d` + `lambda_dz` refused. The options considered were:
(a) reuse `ediff.in` and `name=`: lines of the form `name+ - name-` are combinations; the existing grouping puts all structures of a combination into one batch (`uses_grouped_batches`, `prepare_train`, `EnergyDifference::resolve`). A BEC-pair file or a flag in the entry would select the BEC difference. Least new infrastructure.
(b) new `bec_pair=<id>` and `bec_pair_sign=+/-` in the comment line, read by `NEP_Charge_Reader`, with a grouping step modelled on `EnergyDifference::read_train`.
In both, test-set pairs are resolved like the test combinations (both structures in the test set).
Loss: per pair p, e_p = sum over atoms and components of (ΔZ_pred - ΔZ_ref)^2 / N; RMSE over pairs with count 9 per pair. Weighted by `lambda_dz` (large values allowed). A relative variant divides by the reference norm.
[CHECK] how `EnergyDifference` obtains per-structure results inside a batch on each device (`NEP_Batch_Data`, `Combination::local`) and whether the same pattern fits the BEC arrays.

## 4. Files to change
`src/main_nep/common/nep_charge_parameters.{cu,cuh}`, `nep_charge_dataset.{cu,cuh}`, `nep_charge_reader.{cu,cuh}`, `nep_output.{cu,cuh}` (header/columns), `nep/../nep_charge/nep_charge.{cu,cuh}`, `nep_charge_vdw/nep_charge_vdw.{cu,cuh}`; stage 2 also `energy_difference.*` or a new `bec_difference.*` and `nep_training.cu` [CHECK]; `doc/nep/input_parameters/` (new pages, `lambda_z.rst`, loss-function page), `specs/traceability.yaml`; tests: new `tests_pytest/test_nep_bec_loss_terms.py`, numpy reference.

## 5. Verification plan (gated, cheapest first)
| stage | content | gate |
|---|---|---|
| 1a | numpy float64 reference of the stage-1 loss on 2-3 tiny structures | by hand check of one value |
| 1b | implementation; byte identity without keywords (R6-3 ctrl s1, 100 generations, bec_rev0 binary as baseline, same flags) | identical `loss.out`, `nep.txt` |
| 1c | tiny training run: loss column vs numpy reference | relative 1e-5 |
| 2a | stage-4 decision with the human, then 2 implementation as 1b/1c plus pair-in-batch tests | AC-5 |
| 3 | docs, traceability, `--suite full`, pytest, reviews | AC-6 |
GPU jobs one at a time; training runs short (generations in the tens).
