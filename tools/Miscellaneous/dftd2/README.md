# dftd2: generators of the DFT-D2 tables (fork only)

These scripts belong to the fork's `dftd2` keyword (see `doc/gpumd/input_parameters/dftd2.rst`). They do not exist in upstream GPUMD. Nothing in the generated tables is typed by hand.

| Script | Output | Input |
|---|---|---|
| `generate_dftd2para.py` | `src/force/dftd2para.cuh`: built-in DFT-D2 C6 and R0 table (Z = 1..86) | `tests_pytest/fixtures/dftd2/dftd2_params.csv`; its sha256 is recorded in the header of the generated file |
| `generate_dftd2qe_table.py` | `src/force/dftd2qe_table.cuh`: table for `table qe` (Quantum ESPRESSO 7.2, `dftd3_version = 2`): C6 of the first reference point of both atoms, and r0ab; Z <= 86, 3741 pairs, double | copies of `dft-d3/pars.f90` and `dft-d3/core.f90` of Quantum ESPRESSO tag `qe-7.2` (commit `b4c5e8deeb7d1863e7553a87b45f8d22c21926a5`) |

## Usage

From the repository root:

```sh
python3 tools/Miscellaneous/dftd2/generate_dftd2para.py [csv] [output]

# QE table: put the two QE files in a directory, e.g. with git show in a QE checkout
git show qe-7.2:dft-d3/pars.f90 > qe_src/pars.f90
git show qe-7.2:dft-d3/core.f90 > qe_src/core.f90
python3 tools/Miscellaneous/dftd2/generate_dftd2qe_table.py qe_src src/force/dftd2qe_table.cuh
```

Run them in a scratch checkout or compare the result with `git diff`; the generated `.cuh` files are tracked.

## Checks

- `tests_pytest/test_dftd2_src_table.py` checks that `src/force/dftd2para.cuh` is byte-identical to the output of `generate_dftd2para.py` and that its values equal the CSV (C6 verbatim, R0 = 1.1 * r0).
- The QE table is checked in the verification records under `specs/verification/` and described in `docs_ja/dftd/06_verification.md`; the reproduction steps are in `docs_ja/dftd/A3_reproduce.md`.
