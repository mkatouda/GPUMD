# ADR-0012: `bec_model` keyword and separate BEC-only model objects

- Status: **Accepted 2026-12-22** (human approved with DR-012).
- Requirement: DR-012. Needed because a new `run.in` keyword and a change of the BEC source of `add_efield`, `compute_dpdt` and `dump_*` touch the run-level contract (AGENTS.md).

## Decision
1. New keyword `bec_model <file>...`; `Force` owns the BEC models (`std::vector<std::unique_ptr<NEP_Charge>>`, separate from `potentials`) and a single accessor `Force::get_bec_source()` that returns the BEC buffer: `potentials[0]`'s when no `bec_model` is set, else the averaged Zbar buffer. `add_efield.cu`, `compute_dpdt.cu`, `dump_xyz.cu`, `dump_netcdf.cu` call this accessor instead of `get_potential(0).get_bec_reference()`.
2. The BEC models are not in `potentials` and are not touched by `multiple_potentials_mode_`; their energy/force/virial go to scratch buffers (stage a) or are not computed (stage b).
3. Averaging is a small kernel (sum over models, scale 1/M) writing one `GPU_Vector<float>` of 9N.
4. The BEC models are computed after the main force computation in the same step, on every step of a run that contains a BEC consumer (`add_efield ... bec`, `compute_dpdt`, `dump_xyz/dump_netcdf ... bec`). (Amended 2026-12-22, human approved: the first draft said "only on steps where a consumer needs the BEC"; `add_efield bec` needs it every step, and skipping steps for `compute_dpdt`/`dump_*` intervals is left as a later optimisation, recorded in VER-0046.)
5. Staged: (a) full `compute()` into scratch, correctness first; (b) BEC-only path in `NEP_Charge` if the speed report (AC-8) justifies it; (b) is accepted only if its BEC equals (a)'s to the stated float tolerance.

## Consequences
- Default path untouched by construction (accessor returns the old buffer); byte-identity tested.
- Stage (a) costs about M extra full evaluations per BEC step (measured in AC-8).
- The BEC models need `need_bec` forced on in their constructors (the run.in scan of `check_need_bec` in a qNEP only sees consumers, which exist whenever `bec_model` is useful).

## Alternatives considered
- Reuse `average` mode: rejected, it mixes energy/force/virial.
- BEC model as a second `potential` entry flagged BEC-only: rejected, it invites accidental mixing into the force path and into `observe` semantics.
