# CLAUDE.md

This file provides guidance to Claude Code when working with code in this repository. (Until 2026-11-18 it was named `AGENTS.md`; the fork no longer uses Codex. Records under `specs/` and `docs_ja/` written before that date say "AGENTS.md" for this file.)

@AGENTS.md

`AGENTS.md` is upstream's contributor and coding-agent guide (added by upstream 3a62eb7c, which deleted `developer/README.md` in the same commit 5b30c8ef); it applies to all work in this repository, including the architecture and extension-point tables. The fork-only rules below add to it and, where they differ, the fork rules decide for fork work (upstream PRs follow upstream's guide).

GPUMD is a CUDA/HIP molecular dynamics package (`gpumd`, `nep`, `tb`, optional `gnep`; replica dynamics is part of `gpumd`). The architecture and extension points are described in `AGENTS.md` (upstream's guide; upstream deleted `developer/README.md`) — read it before adding keywords, potentials, ensembles, or actions. User manual: `doc/`.

## Scope of these rules

This fork (mkatouda/GPUMD) develops dielectric-response features on top of upstream
brucefan1983/GPUMD. The process rules below, `specs/`, and `.claude/` are fork-only:
never include them in upstream PRs (build upstream PR branches from `upstream/master`
and cherry-pick only code, tests, examples, and `doc/` changes). Upstream code style
and conventions (Build / Tests / Architecture sections) always apply.

## Authority and specifications

Approved files under `specs/` are the source of truth. Priority: requirements
(`specs/requirements/`), design (`specs/design/`), ADRs (`specs/decisions/`), this
file, tests, implementation, comments. Each requirement has an ID (e.g. `DR-012`).

- Ambiguous or contradictory requirement → stop and report `SPEC_CONFLICT`; ask the
  human. Never implement a guessed interpretation.
- Spec changes require human approval. Implementation and tests may proceed
  autonomously only within an approved spec.
- Upstream behavior is a contract: changes to existing keywords, file formats, or
  default numerics need an ADR and an explicit regression-suite result.

## Scientific standard

Correctness, traceability, reproducibility, and verification outrank speed.
Never invent reference values, loosen tolerances merely to pass, hide instability
(e.g. by thermostat damping or clamping), regenerate golden files to make a test
pass (`--update-golden` only with human approval and a stated reason), or call a
regression comparison "validation". Keep verification (analytic/limiting cases),
regression (baseline vs candidate binary), and validation (DFT/experiment) separate,
and document the source, settings, and uncertainty of every reference value.

## Required workflow

1. Read the task and all linked requirements, design notes, ADRs, and existing tests;
   read `AGENTS.md` (architecture and extension points) before adding keywords, potentials, ensembles, or actions.
2. State affected requirement IDs and planned files; get the plan approved.
3. Add a failing test first when practical (`tests_pytest/`, or a new case in
   `tests_regression/manifest.json` for run-level behavior).
4. Make the smallest conforming change; keep CUDA and HIP paths in sync via
   `gpu_macro.cuh`, and mirror changes into the replica copies (`src/force/replica/`) where applicable.
5. Build warning-clean (`make CUDA_ARCH="-arch=sm_86" -j4`), run clang-format (changed code only, see Build), focused
   pytest, and `run_regression.py --suite full` against the `master` baseline binary.
6. Check, as applicable: units, energy/force/virial consistency (finite difference),
   energy conservation in NVE, translational/rotational invariance, atom-order and
   periodic-image invariance, charge neutrality, Ewald/PPPM convergence, float vs
   double agreement, and determinism across runs.
7. Update `specs/traceability.yaml`, the `doc/` manual for user-facing keywords, and examples.
8. Obtain independent reviews (see Delegation) for any force/physics/kernel change.
9. Report per "Completion report".

## Delegation to subagents

After the plan is approved, delegate the actual implementation (edits, builds, test
runs) so the main thread is not filled with build/test noise. The main thread owns
task understanding, spec decisions, plan agreement with the human, and the final
report. This does not relax any other rule in this file.

- **Agent types.** Implementation → `subagent_type: "gpumd-implementer"`
  (`.claude/agents/gpumd-implementer.md`: no `Agent`, `WebFetch`, `WebSearch`) with
  `isolation: "worktree"` by default, so the parent reviews the real diff before
  merging it. Do not skip the worktree merely for convenience. Investigation/survey
  only → `subagent_type: "Explore"` (cannot edit), not `fork`/`general-purpose`.
- **Verify, don't trust.** Re-run/inspect `git status`, `git diff`, test and
  regression output yourself before accepting a subagent's "tests pass".
- **Independent review on a separate lineage.** Reviews run as fresh (non-fork)
  agents from `.claude/agents/`: `numerical-gpu-reviewer`,
  `physics-dielectric-reviewer`, `api-compat-reviewer`. Give them the diff and
  specs, not the implementer's conclusions.
- **Prompts are scope contracts.** State files/specs in scope, files out of scope,
  that commits and destructive git operations are forbidden unless the human asked,
  and that ambiguity means stop with `SPEC_CONFLICT`.
- **Short agent reports, no progress chatter.** Tell every subagent in its prompt to
  return one concise final report (outcome, files changed, exact commands and key
  numbers, open issues; aim for ~30 lines or fewer, no narrated steps, no pasted
  logs) and to send no intermediate progress messages. The parent likewise
  does not relay routine progress; it speaks up only for results, blockers,
  `SPEC_CONFLICT`, or decisions needed from the human.
- **No overlapping concurrent delegation.** Confirm parallel subagents touch
  disjoint files.
- **GPU contention.** Only one subagent at a time runs GPU-heavy builds/tests unless
  the human approves otherwise.
- **Technical backstops** (not a substitute for the above): `.claude/settings.json`
  denies `git reset --hard`, `git commit --amend`, and force-push, and a `PreToolUse`
  hook warns on edits under `specs/` or `fixtures/golden/`.

### Gated, staged measurement

Before delegating an expensive study (long MD, PPPM/Ewald convergence scans, NEP
training, many GPU-hours), first design one cheap diagnostic that could predict
NO-GO (a small system, a few steps, a single number; minutes, not days). The
delegation prompt must (1) list the stages in order, cheapest first, (2) give each
stage a numeric gate criterion, and (3) say "if the criterion is not met, stop there
and report". Later stages start only after the parent reads the earlier result and
the human agrees.

### Keep command output short

Long logs stay in context for every later turn. Pipe builds through
`2>&1 | tail -30`, use `pytest -q` and `-m "not slow"`/`-k` for focused runs, and add
`--output-on-failure`-style verbosity only on the failing subset. Run only the tests
of the area you changed; run `run_regression.py --suite full` once, before the final
report. Large files (> ~40 KB) are read in parts (`grep -n`, then `Read` with
`offset`/`limit`), never whole.

## Git policy

Do not commit unless asked. Never force-push, rewrite history, amend a human commit,
or commit generated outputs (`*.out`, dumps, trained `nep.txt`, regression run dirs).
One atomic commit per task, with requirement IDs in the message.

## Generated outputs

Keep generated files out of the tracked source tree. `run_regression.py` writes
`tests_regression/.work/` and `tests_regression/reports/` (both git-ignored; `--keep-all`
keeps them, so delete them when done). Run manual `gpumd`/`nep` jobs in a scratch
directory, never in the repository root or `src/`. Binaries (`src/gpumd*`, `src/nep*`)
are git-ignored. Never run `gpumd` inside `examples/<name>/` (see `.claude/rules/examples.md`;
copy to scratch). Before reporting a task done, `git status`
must show no `*.out`, dumps, `nep.txt`, `*.h5`/`*.npy`, or run directories; the
`PostToolUse` subagent audit hook flags them.

## Known test results (not regressions; do not investigate unless your change touches them)

Measured 2026-11-02 on RTX A6000 (sm_86), CUDA from `/usr/local/cuda`, built with
`make CUDA_ARCH="-arch=sm_86" -j4` (this machine is sm_86, not sm_89):

- `pytest -m "not slow"` in `tests_pytest/`: 738 passed, 480 skipped, 0 failed (about 10 min).
  Python deps are not installed system-wide; use the conda env
  `/home/katouda/miniforge3/envs/py312-gpumd` (`ase calorine numpy pytest hypothesis`), e.g.
  `/home/katouda/miniforge3/envs/py312-gpumd/bin/python -m pytest -m "not slow" -q`.
- `run_regression.py --suite full`, once with the SAME binary as baseline and candidate and
  once with a `master` build (`3b2c8db8`, identical `src/` to `develop`) as baseline:
  both gave 218 passed, 37 failed, relations 25/25 passed, and exactly the same 37
  failing cases. Identical sources failing identically means these are run-to-run
  differences (non-determinism on this GPU), not regressions: `nvt_bdp`, `npt_scr_iso`,
  `heat_bdp`, `deform_npt_tri`, `pimd_scr`, `replicate_default_velocity`,
  `replicate_velocity_unseeded`, `graphene_hac`, `graphene_hnemd_shc`,
  `graphene_nemd_shc`, `silicon_liquid_transport`, `ilp_{nep,tersoff,tmd_sw}_compute`, and
  the `train_*` NEP/qNEP/TNEP/vdW training cases. A change is suspect only if a case
  OUTSIDE this list fails, or if a listed case fails in a way other than small numeric
  differences. Re-measure the list when the GPU, CUDA version, or flags change.

After the upstream merge (5c67f365, 2026-11-18, VER-0037): `run_regression.py --suite full` with MERGE as baseline and candidate gave 220 passed, 37 failed
(relations 25/25), the same count and the same 14 non-train cases as above; the non-deterministic set is unchanged. Against a `master` (5c67f365) baseline the
only failures outside that set are the fork-only dftd2 cases and two dftd3 cases that differ by float rounding (upstream's C6 rewrite).

`pytest -m "not slow"` after the merge (2026-11-18, VER-0037 addendum): upstream's fixture models are nep.txt format 1, which calorine 4.1 (latest release) cannot
read: about 760 tests fail or error at setup with `Failed to parse line 6 from .../fixtures/models/*.txt` (the same on upstream `5c67f365`). Use calorine master
(GitLab materials-modeling/calorine, commit `71cc2c65` or later; install into a scratch directory and set `PYTHONPATH`, do not change the shared env): 1379 passed,
7 failed, 639 skipped. The 7 failures are `test_io_compute_commands.py::test_command_io[*-compute_msd]` (calorine master renamed the `read_msd` columns to `msdx` ...;
the test expects `msd_x`), not gpumd results. The skipped count (639, was 480) is not explained yet.

After ADR-0008 (dftd3 C6 weights normalised per atom, VER-0038, 2026-11-18): `run_regression.py --suite full` with the pre-change `develop` as baseline gave
217 passed, 40 failed (relations 25/25); outside the non-deterministic set only `dftd3_single_late` and `dftd3_kspace_one_each` (restart.xyz, relative 3e-12, float
rounding; against upstream 5c67f365 the difference is smaller, 6e-14) and `qnep_pppm_future_bec` (qNEP PPPM, no D3; pppm float noise). BJ results of `dftd3` now
agree with the pre-ADR-0008 binary within rounding, not bit for bit (DR-003 AC-3 amended; `test_dftd3_zero.py` compares with the DR-001 AC-1 caps).

After flexible ZBL for charge models (DR-007, VER-0040, 2026-11-21): `pytest -m "not slow"` with calorine master: 1461 passed, 7 failed (the same `compute_msd` ones),
641 skipped; `run_regression.py --suite full` against the pre-change develop: 220 passed, 37 failed, all in the non-deterministic set above. Flexible ZBL for qnep1/2/3 is a
deliberate divergence from upstream (which restricts it to model `nep`): expect a merge conflict there and keep `test_flexible_zbl_charge_guard.py` passing. AC-8 (v5.9.1
reference) is open.

After `check_stability` (DR-008) and the thermostat `seed` token (DR-009, VER-0041, 2026-11-21): `pytest -m "not slow"` with calorine master: 1538 passed, 7 failed (the same
`compute_msd` ones), 641 skipped; `run_regression.py --suite full` against the pre-change develop: 220 passed, 37 failed, all in the non-deterministic set above. Both are opt-in
(no keyword, no change). `check_stability` cost (idle GPU, interval 100, four criteria): +1.4 % at 256 atoms, +0.02 % at 39 304 atoms; HIP is not built.

After the second upstream merge (a0555f0d, 2026-11-29, includes upstream's D3(0), ADR-0009, VER-0042): `run_regression.py --suite full` against the pre-merge `develop` (both built with `-DDEBUG`) gave 256 passed, 1 failed (`replicate_after_run`, an upstream stdout typo fix), relations 25/25; no known non-deterministic case failed in that run. `pytest -m "not slow"` with calorine master: 1575 passed, 10 failed before the D3 test update (7 `compute_msd`, 3 `test_dftd3_zero.py`), `test_dftd3_zero.py` 85 passed after it. D3(0) now follows upstream (single-precision CN); the `pbe:graphite` virial bound is 1.5e-5 eV (ADR-0009).

## Test execution policy

Tests longer than a few minutes are marked `slow` (pytest) and excluded from the
default quick loop; they still must pass before completion. Timeouts detect hangs
and must never paper over an unresolved hang or nondeterminism.

## Completion report

Report requirement IDs, files changed, exact commands, results, tolerances,
conservation/consistency diagnostics, GPU arch and CUDA version used, limitations,
residual risks, and the next task. A task is incomplete while any acceptance
criterion or BLOCKER/MAJOR review finding is open. Traceability `status` is one of
`implemented`, `partial`, `planned`; never report `partial` as implemented.

## Build and tests

Needs `nvcc` and a GPU. Build from `src/` (outputs `gpumd nep tb`):

```bash
cd src && make CUDA_ARCH="-arch=sm_86" -j4 2>&1 | tail -30
```

The default arch (sm_60) fails on CUDA 13.x; run `make clean` after changing arch/flags. Keep
code warning-clean. HIP: `make -f makefile.hip`; optional `make gnep`; CMake is also available.
Source-edit details (clang-format scope, CUDA/HIP and replica-copy sync) are in
`.claude/rules/gpu-src.md`.

Tests (all need a GPU and built binaries): `tests_pytest/` (main suite; `--update-golden` only
deliberately), `tests_regression/` (baseline vs candidate; acceptance is `--suite full`, see
`CONTRACT_SUITES.md` and the `/regression` skill), `tests_regression/tb/` (`tb`). Run only the area you
changed; the full regression once, before the final report. Architecture: read
`AGENTS.md`; implement keywords in the owning module, not in `Run`.
