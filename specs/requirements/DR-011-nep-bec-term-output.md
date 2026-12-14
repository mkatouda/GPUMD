# DR-011: decomposition of the charge_transfer qNEP BEC into an explicit term and a descriptor term (`nep` prediction output)

- Status: **Approved 2026-12-14** (human approved DR-011, ADR-0011 and DES-0007 as drafted, open points 1-4 accepted as recommended).
- Origin: polymer-apps request `GPUMD-polymer-apps/docs/gpumd-requests/2026-12-14_qnep_charge_transfer_internals.md`. The requester decided that only its option 4 is requested (options 1-3: `h_a`, pair transfers, direct `P` output, are not requested). Verified against GPUMD `1948234b`.
- Related: DR-005 / ADR-0006 / DES-0005 (charge_transfer model; Term A and Term B of its BEC), DES-0007 (design), ADR-0011.
- Purpose: diagnosis only. For a trained `charge_transfer` qNEP, the BEC is `Z_k = dP/dr_k` with `P = sum_a h_a V_a`. The two terms of that derivative are already computed separately in `nep` (kernels `ct_find_bec_B` and `ct_find_bec_A_*`). The requester wants both written out to find out whether an under-estimated local component of Z comes from the radial pair function phi (explicit term) or from the position dependence of `h` through the descriptors (descriptor term). There is no guarantee that the output reveals the cause; the model is not improved.
- Upstream behavior is a contract: without the new keyword, all outputs and files are bit-identical to the current binary. Scope: `nep` in prediction mode (`prediction 1`); no `gpumd`, no replica, no training path, no loss.

## Requirement
R1. New `nep.in` keyword `output_bec_terms <0|1>` (default 0 = off). When 1, in prediction mode, the files `bec_exp_train.out`, `bec_des_train.out`, `bec_exp_test.out`, `bec_des_test.out` are written next to `bec_train.out` / `bec_test.out` (the test files exist when the test set exists, as for `bec_test.out`).
R2. Definition (Z in e, including the factor `sqrt(epsilon_inf)` that is part of the reported BEC):
 - explicit term `Z^exp_{k,ab}`: `dP_b/dr_{k,a}` with the network outputs `h` held fixed (the pair function phi and the pair vector `r_kb` are differentiated), i.e. `sum_a h_a dV_{a,b}/dr_{k,a}` (Term B of DES-0005 section 3);
 - descriptor term `Z^des_{k,ab}`: `sum_a (dh_a/dr_{k,a}) V_{a,b}` (Term A of DES-0005 section 3);
 - `Z = Z^exp + Z^des`; `Z` is the array of `bec_train.out` / `bec_test.out`.
R3. File format of each new file: one line per atom, in the atom order and structure order of `bec_train.out`, nine numbers with the array index `3*beta + alpha` (`dP_beta/dr_alpha`), as the prediction columns of `bec_train.out`. There is no reference column (no reference exists for a term). Print format `%.8g` (not the `%g` of `bec_train.out`: with 6 digits, |Z| > 1 is printed with a step of 1e-5, which would make AC-2 unreachable; decided by the human 2026-12-14 after a SPEC_CONFLICT found in the first implementation). `bec_train.out` itself keeps `%g`.
R4. `bec_train.out`, `bec_test.out`, `charge_*.out`, `energy`/`force`/`virial` outputs and `descriptor.out` are not changed by the keyword (bit-identical with and without it).
R5. The keyword is accepted only when `prediction 1`, the model is a `charge_transfer` model (`qnep2`/`qnep3` with `charge_transfer`), and the structure sets have BEC labels (`bec` property), because `nep` computes the BEC only then; otherwise it is an input error naming the keyword and the reason. Value other than 0 or 1, wrong parameter count, repeated keyword: input errors.
R6. `doc/nep/input_parameters/` gets a page for the keyword (definitions, units, sign, scale, index convention, the translation-invariance statement below); `doc/nep/output_files/` gets the new files; the theory page `doc/theory/qnep_charge_transfer.rst` states the decomposition.

## Acceptance criteria
- AC-1. Without the keyword, a prediction run of the requester's R6-3 ctrl s1 model (and of a small synthetic case) gives outputs byte-identical to a baseline `nep` built from `1948234b` with the same flags (`-DDEBUG`, one GPU); and with the keyword on, the existing files are byte-identical to the keyword-off run. Comparison with `bec_rev0` (release build) is reported with its float noise.
- AC-2 (amended by the human 2026-12-14; the original gate was 1e-6 absolute). `Z^exp + Z^des` equals the printed `bec_*.out` within the rounding of its `%g` print, i.e. |exp + des - bec| <= 5e-6 * |bec| + 1e-7 (e), on every atom of the requester's 49 train + 20 test structures (the test set is run as a second prediction, because prediction mode writes no test files) and of a synthetic set. Reason: `bec_train.out` itself is printed with 6 significant digits (kept unchanged by R4), so a 1e-6 absolute comparison against it is not decidable for |Z| > 1; measured max difference 5.1e-6 e on the real data with 0 violations of the bound. This check shows print consistency only (des is defined as total - exp); the correctness of each term is established by AC-3.
- AC-3. Independent float64 numpy reference (the existing charge_transfer reference of `tests_pytest/test_qnep_charge_transfer_bec.py`, extended): `Z^exp` equals the finite difference of `P` with `h` frozen, `Z^des` equals FD of total minus `Z^exp`; float tolerance as DR-005 A1 (stated in the test).
- AC-4. `sum_k Z^exp_k = 0` and `sum_k Z^des_k = 0` per structure (translation invariance of `V_a` for fixed `h`, and of `h_a`), tested to the float tolerance; if a term fails it is documented as not satisfying it.
- AC-5. The refusals of R5 and malformed values are tested (error text names the keyword).
- AC-6. Docs (R6), `specs/traceability.yaml`, warning-clean build, focused pytest, `run_regression.py --suite full` (nothing changes without the keyword), independent reviews (numerical, API).
- Not in scope: options 1-3 of the request (`h_a`, pair transfers, direct `P`); `gpumd` / `dump_xyz` output of the terms; HIP verification (no AMD GPU, stated as unverified); any change to training or to the model; the requester's analysis of `Z_vu` (their AC 6).

## Open points for the human (recommendation in brackets)
1. Keyword name `output_bec_terms` and file names `bec_exp_*.out`, `bec_des_*.out` (as proposed by the requester) [accept].
2. Nine columns, prediction only, no reference column [accept].
3. The keyword needs BEC labels in the data, like `bec_train.out` (the requester's inputs, including the DFPT structure V1, have labels) [accept; a label-free mode would change when `nep` computes the BEC, a larger change].
4. Scope `nep` prediction only (no `gpumd` output) [accept; `gpumd` has `dump_xyz bec` for the total only].
