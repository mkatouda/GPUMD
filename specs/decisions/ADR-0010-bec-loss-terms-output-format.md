# ADR-0010: opt-in BEC deviation / pair-difference loss terms; `loss.out` columns appended only when active

- Status: **Accepted 2026-12-09** (human approved with DR-010).
- Requirement: DR-010. Needed because AGENTS.md treats `loss.out` format and default numerics of `nep` as an upstream contract.

## Context
`loss.out` has a fixed column set (`print_nep_charge_header`), and the fitness of `NEP_Charge` / `NEP_Charge_VDW` is `energy + charge + bec` per element slice. The requester needs two more BEC loss terms (DR-010). Upstream already has a pair mechanism for energies (`lambda_d`, `ediff.in`, `name=`, grouped batches), which `NEP_Charge` uses.

## Decision
1. New keywords are opt-in with default 0; nothing changes without them (bit-identical `loss.out`, `nep.txt`, predictions).
2. New `loss.out` columns are appended after the existing ones and only for active terms; the existing columns keep their positions and names. Readers that take columns by position keep working.
3. The new terms are computed from the forward BEC only (SNES needs no gradients) and added to the fitness in the same place and with the same per-element-slice convention as `fitness_bec`.
4. Stage 2 pair grouping uses the upstream `uses_grouped_batches` / `prepare_train` hooks of the reader, with new marks in the xyz comment line, `bec_pair=<id>` and `bec_pair_sign=+|-` (human decision 2026-12-09, option (b)): a new class does the grouping, `energy_difference.cu` stays unchanged, and `lambda_d` together with `lambda_dz` is an input error in this version. The marks are read only when `lambda_dz > 0`.
5. The change is local to `src/main_nep/common/nep_charge_*` and the two charge models; no change to `gpumd`, to the `nep.txt` format, or to other models.

## Consequences
- Easy to revert (opt-in); the existing regression and the byte-identity test (DR-010 AC-1) prove the default is unchanged.
- The two charge models duplicate the evaluation code (`nep_charge.cu`, `nep_charge_vdw.cu`); the new code goes into the shared `common/nep_charge_dataset.cu` and is called from both.

## Alternatives considered
- Always print the new columns (zeros when off): rejected, it changes `loss.out` for everyone.
- Gradient-based training of ΔZ: out of scope (SNES).
