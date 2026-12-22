# DES-0008: BEC from separate model(s) (design for DR-012)

- Status: **Approved 2026-12-22** with DR-012 / ADR-0012. Facts read from `b64adf1f`.

## 1. Existing structure
- BEC consumers call `force.get_potential(0).get_bec_reference()`: `add_efield.cu:117`, `compute_dpdt.cu:143`, `dump/dump_xyz.cu:420`, `dump/dump_netcdf.cu:1025`. `Potential::get_bec_reference()` defaults to an empty dummy; `NEP_Charge` and `NEP_Charge_VDW` return `nep_data.bec`.
- `NEP_Charge::check_need_bec(run_input)` scans run.in for `compute_dpdt`, `dump_* ... bec`, `add_efield ... bec`; the BEC buffer (9N floats, layout `bec[atom + N*(3*beta+alpha)]`) is filled inside `compute_small_box` / `compute_large_box` after the force part when `need_bec && charge_transfer` (kernels `ct_find_bec_B_*`, `ct_find_bec_A_radial/angular_*`, then `sqrt_epsilon_inf` scaling).
- `add_efield.cu` (lines ~168-201) decides `bec`/`charge` mode from `is_nep_charge_` of the main potential; `Cannot use bec for non-qNEP models` for non-qNEP.
- `Force::compute_potentials` implements `observe`/`average`; `average` sums energy, force, virial.

## 2. Change (stage a)
- `Force`: member `std::vector<std::unique_ptr<NEP_Charge>> bec_models_`, `GPU_Vector<float> bec_mean_`, scratch `potential/force/virial` buffers (allocated once, sized from the atom count, reused), parser for `bec_model` (in `Force::parse_*` next to `potential`), validation (R1, R4, R5), method `compute_bec_models(box, position, type, group)` called from `Force::compute` after the main potential and only when `need_bec` is true for any consumer, and `GPU_Vector<float>& get_bec_source()`.
- New kernel `average_bec` (sum of M buffers, scale 1/M; M known at launch; fixed summation order over models for determinism).
- `NEP_Charge`: constructor option to force `need_bec = true` for BEC models (no run.in scan for them); no other change in stage (a).
- Consumers: replace the four accessor calls with `force.get_bec_source()`.
- `add_efield.cu`: `is_nep_charge_` mode decision must also allow `bec` when `bec_model` is set and the main potential is not qNEP; charge mode unchanged.
- Restrictions R5 are checked at parse time; `multi_replica` is refused in `Replica` setup if `bec_model` is present (check the existing replica entry point for where input is validated).

## 3. Change (stage b, only if AC-8 justifies)
A `bec_only` flag on `NEP_Charge::compute*` that skips force/energy/virial accumulation and Ewald/PPPM. Questions to answer by reading the code before stage b: which of the charge-transfer kernels depend on the energy/force path (the network forward pass and descriptor computation are needed for `h`; `ct_find_bec_*` need `h` and its gradient w.r.t. descriptors, Term A), and whether any long-range solve is needed for P (expected: no, P is pair-form).

## 4. Tests (planned)
`tests_pytest/test_bec_model.py`: AC-2..AC-7 on a small synthetic charge_transfer qNEP set (existing DR-005/DR-011 fixtures), baseline-vs-candidate byte identity (AC-1), refusal cases (AC-7). The requester's real models (M2c, C all_s1/all_s2, 248-atom structure) are used for AC-3, AC-6 and AC-8 and are read-only inputs in `GPUMD-polymer-apps`; their sha256 are recorded in the verification note.

## 5. Open items found while drafting
- (Decided 2026-12-22: BEC models run every step; interval skipping is a later optimisation, ADR-0012 item 4.) Whether the BEC models' per-step cost can be amortized (compute only on steps where a consumer needs BEC: `compute_dpdt` interval, `dump_xyz` interval; `add_efield bec` needs it every step).
- Atoms ordering: `Force` may reorder atoms (neighbor sorting)? The BEC buffers are per atom in run order for the main potential; the BEC models must use the same order. Confirmed from code reading in the implementation step, not assumed.
