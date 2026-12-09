# DR-010: BEC deviation (δZ) and pair-difference (ΔZ) loss terms for the qNEP training (`nep`)

- Status: **Approved 2026-12-09** (human approved DR-010, ADR-0010 and DES-0006 as drafted; keyword names and the deviation / ASR conventions approved earlier the same day). Implementation: stage 1 first.
- Origin: polymer-apps request `GPUMD-polymer-apps/docs/gpumd-requests/2026-12-09_nep_bec_deviation_loss.md` (PTFE qNEP does not reproduce the change ΔZ of the BEC under atomic displacements; the current loss `lambda_z * RMSE(Z)` sees mostly the mean charge).
- Related: DR-005 / ADR-0006 (qNEP BEC, `charge_transfer`), DES-0006 (design), ADR-0010.
- Upstream behavior is a contract: without the new keywords the behavior, `loss.out`, `nep.txt` and all outputs are bit-identical to the current binary. Scope: `nep` training of the charge models (`nep_charge`, `nep_charge_vdw`); no `gpumd` change.
- There is no guarantee that the terms improve the physical result (they help only if the loss form is the cause); the effect is judged by the requester.

## Requirement
R1 (stage 1, "deviation"). Keyword `lambda_z_dev <weight>` (default 0 = off; weight >= 0). For every training/test structure with a BEC label and every element t with N_t >= 2 atoms in it, the predicted and the reference BEC get the mean over the atoms of that element in that structure subtracted (per component, 9 components): δZ_i = Z_i - <Z>_t. The loss term is `lambda_z_dev * RMSE(δZ_pred - δZ_ref)`, averaged over structures, atoms and components with the same convention as `get_rmse_bec`. Elements with one atom in a structure contribute nothing. The existing `lambda_z` term is unchanged.
R2 (stage 2, "pair difference"). Keyword `lambda_dz <weight>` (default 0 = off). Pairs of structures (+, -) given in the data by two tokens in the comment line of `train.xyz` / `test.xyz`, `bec_pair=<id>` (any word) and `bec_pair_sign=+` or `bec_pair_sign=-`, define ΔZ_i = [Z~_i(+) - Z~_i(-)]/2 with the acoustic-sum-rule corrected Z~_i = Z_i - (1/N) sum_j Z_j (per structure, per component; the same correction for prediction and reference). The loss term is `lambda_dz * RMSE(ΔZ_pred - ΔZ_ref)`. Both structures of a pair are evaluated in the same batch on the same device. The weight may be set large because ΔZ is small (0.006-0.03 e per component); there is no relative-error variant (decided 2026-12-09). A pair needs exactly one `+` and one `-` structure in the same file, with the same number of atoms and the same types in the same order; anything else is an input error naming the file and line. `lambda_dz > 0` together with `lambda_d > 0` is an input error in this version. The pair marks are read only when `lambda_dz > 0` and ignored otherwise; the batch grouping of the training set then keeps both structures of a pair in one batch, and `bec_pair` / `lambda_dz` change nothing when absent.
R3. `loss.out` gets one train and one test column for each active new term, appended after the existing columns (existing column positions and names do not change). Without the keywords the file is bit-identical to the current one.
R4. Both keywords are accepted only for the charge models that have BEC (qnep1/2/3, with and without vdw); for other models they are an input error. A structure set without BEC labels with a nonzero weight is an input error naming the keyword.
R5. The new terms enter the fitness per element slice exactly as `fitness_bec` does (same `has_type` assignment, same accumulation), in `nep_charge` and `nep_charge_vdw`.
R6. `doc/nep/input_parameters/` gets pages for the new keywords and the `loss.out` columns; `lambda_z.rst` and the loss-function page refer to them.

## Acceptance criteria
- AC-1. Without the new keywords, restart of the requester's R6-3 ctrl s1 case for 100 generations: `loss.out` and `nep.txt` are byte-identical to the current binary (`/home/katouda/bin/GPUMD/bec_rev0`) built with the same flags (`-DDEBUG`), on one GPU, for qnep1/2/3 and a vdw variant where a case exists.
- AC-2. A two-structure, few-atom test (two element types, one element with a single atom) reproduces the loss values of an independent float64 numpy calculation (mean subtraction per element, single-atom exclusion, ASR correction, pair orientation, the normalisation of R1) to the float tolerance (relative 1e-5).
- AC-3. `loss.out` has the appended columns only when a keyword is active; headers identify them.
- AC-4. Refusals of R4 are tested (wrong model, no BEC labels, negative weight, wrong parameter count).
- AC-5. Stage 2: a pair split across batches or devices cannot occur (tested with a batch size smaller than the number of structures and with more than one device if available; otherwise stated as not tested); unpaired or malformed pair marks are input errors naming the file and line.
- AC-6. Docs (R6), `specs/traceability.yaml`, build warning-clean, `run_regression.py --suite full` (training cases unchanged without keywords), `pytest` for the new tests, independent reviews (numerical, API).
- Not in scope: gradient-based training, new data formats other than the pair mark, `gpumd`/replica, HIP verification (no AMD GPU; stated as unverified).

## Decided points (human, 2026-12-09)
1. Keyword names `lambda_z_dev` (stage 1) and `lambda_dz` (stage 2). Order: stage 1 first, then stage 2.
2. Deviation: mean over the atoms of the same element within the structure; one-atom elements excluded.
3. ASR: the correction Z - sum Z / N applies to ΔZ in stage 2 (prediction and reference alike); it is not applied in stage 1.
4. Stage 2 (human, 2026-12-09): (b) new marks `bec_pair=<id>` / `bec_pair_sign=+|-` with a new class (`BecDifference`); `energy_difference.cu` is not changed (its static grouping functions are not shared; the ~40 lines are duplicated). `lambda_d` and `lambda_dz` together: input error in this version. No relative-error variant.
