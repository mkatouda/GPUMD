# ADR-0011: opt-in prediction output of the two BEC terms of charge_transfer qNEP

- Status: **Accepted 2026-12-14** (human approved with DR-011).
- Requirement: DR-011. Needed because AGENTS.md treats the `nep` output files as a contract.

## Decision
1. New keyword `output_bec_terms` (default 0) in `nep.in`; without it nothing changes (bit-identical outputs).
2. New files `bec_exp_{train,test}.out` and `bec_des_{train,test}.out` are written only with the keyword; existing files are never altered, also with the keyword on.
3. The total BEC is not recomputed: the explicit term is a copy of the BEC buffer taken right after the explicit-term kernel (which writes, not adds), and the descriptor term is `total - explicit` at output time. The total therefore keeps its exact float value and summation order.
4. Local change in `src/main_nep/nep_charge/nep_charge.cu`, `common/nep_charge_dataset.*`, `common/nep_charge_parameters.*`; no change to `gpumd`, `nep.txt`, the loss, or other models.

## Consequences
- Easy to revert; the default path is untouched by construction and by the byte-identity test.
- The descriptor term carries the float rounding of the difference (about 1e-7 relative to the total); stated in the docs.

## Alternatives considered
- Separate accumulation buffer for Term A and `Z = B + A` at the end: rejected, it changes the summation order of the total BEC (the existing kernels add Term A atomically onto the stored Term B).
- Options 1-3 of the request (`h_a`, pair transfers, direct `P`): not requested by the requester's decision of 2026-12-14.
