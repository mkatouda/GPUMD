"""Explicit and descriptor terms of the charge_transfer qNEP BEC (DR-011, keyword output_bec_terms).

The BEC of a charge_transfer model is Z_k = sqrt(eps_inf) dP/dr_k with P = sum_a h_a V_a. The term
with the network outputs h held fixed is the explicit term (files bec_exp_*.out), the remaining
part (the position dependence of h through the descriptors) is the descriptor term
(bec_des_*.out). Synthetic random-weight models of VER-0032/VER-0035 (nt = 2); the float64 numpy
reference of P is ct_bec_fd.q_and_P (VER-0032). Tolerances, all stated where used:
  - PRINT: the term files print `%.8g`, bec_train.out (unchanged) prints `%g` (6 significant
    digits), so exp + des differs from the printed total by up to 5e-6 relative to |bec| plus the
    8-digit rounding of the two terms; closure is tested with that bound (not a tolerance on the
    computation).
  - SUM: sum over atoms of a term per structure/component, float accumulation of N <= 45 terms.
  - FD_EXP: central FD (delta 0.002 A) of P with h frozen, float64 reference vs float32 kernel.
  - FD_DES: FD of the full pipeline with h recomputed by a float32 prediction run (steps 0.02 and
    0.04 A, Richardson-extrapolated), minus the float64 explicit FD; the float32 noise of h
    limits it (DR-005 A1 gate is 1e-3 e).
"""
import subprocess
import sys

import numpy as np
import pytest

from conftest import NEP_EXECUTABLE, REPO_ROOT

pytestmark = pytest.mark.fast

VER = REPO_ROOT / 'specs' / 'verification'
S32 = VER / 'VER-0032-qnep-charge-transfer-gpu' / 'scripts'
S35 = VER / 'VER-0035-nep-charge-transfer-trainer' / 'scripts'
if not (S32 / 'ct_bec_fd.py').exists() or not (S35 / 'make_ct_trainer_inputs.py').exists():
    pytest.skip('VER-0032/VER-0035 generator scripts not present', allow_module_level=True)
sys.path.insert(0, str(S32))
sys.path.insert(0, str(S35))
import ct_bec_fd as fd  # noqa: E402
import make_ct_trainer_inputs as mt  # noqa: E402

PRINT_REL = 5e-6  # half unit of the 6th significant digit of bec_train.out
PRINT_ABS = 1e-7  # 8-digit rounding of exp and des
SUM_ABS = 1e-5  # e; float sum of up to 45 terms of |Z| <~ 1 (measured 3.3e-6, VER-0045)
FD_EXP_ABS = 2e-5  # e (measured 2.6e-6: float32 kernel, VER-0045)
FD_DES_ABS = 5e-4  # e (measured 2e-4; DR-005 A1 gate is 1e-3)
DELTA = 0.02  # FD step of the full pipeline (h recomputed in float32)
DELTA_EXP = 0.002  # FD step with h frozen (float64 only)
RC_PHI = 4.0
NT = 2
TRAIN = [3, 1]  # mk.STRUCTURES: thin n12 L7.5 and thick n45 L14
TEST = [4]  # thin n10 L6 (test.xyz is present but unused in prediction mode)
FD_ATOMS = {0: list(range(12)), 1: [0, 9, 20, 33, 44]}


def run_nep(directory, extra_input=''):
    return subprocess.run([str(NEP_EXECUTABLE)], cwd=directory, capture_output=True, text=True)


def setup(directory, with_ct=True, extra='', train=TRAIN, test=TEST, with_test_labels=True):
    """nep.txt/nep.in/train.xyz/test.xyz of the synthetic model in directory (prediction 1)."""
    mk = mt.load_mk()
    directory.mkdir(parents=True, exist_ok=True)
    mt.write_model(str(directory / 'nep.txt'), mk, 1, 4.0, 3.5, RC_PHI, with_ct, NT, 2)
    mt.write_nep_in(str(directory / 'nep.in'), mk, 4.0, 3.5, RC_PHI, with_ct, 2, NT, 1, extra)
    structs = mt.make_structures(mk, train, NT)
    mt.write_train_xyz(str(directory / 'train.xyz'), mk, structs)
    if test:
        mt.write_train_xyz(str(directory / 'test.xyz'), mk, mt.make_structures(mk, test, NT))
    return mk, structs


def read(path, ncol):
    return np.loadtxt(path, ndmin=2)[:, :ncol]


def per_structure(data, structs):
    out, start = [], 0
    for pos, _, _ in structs:
        out.append(data[start : start + len(pos)])
        start += len(pos)
    assert start == len(data)
    return out


@pytest.fixture(scope='module')
def case(tmp_path_factory):
    d = tmp_path_factory.mktemp('terms')
    mk, structs = setup(d, extra='output_bec_terms 1\n')
    result = run_nep(d)
    assert result.returncode == 0, result.stdout[-500:] + result.stderr[-500:]
    return d, mk, structs


def test_files_exist_with_nine_columns(case):
    d, _, structs = case
    n_train = sum(len(s[0]) for s in structs)
    for kind in ('exp', 'des'):
        data = np.loadtxt(d / f'bec_{kind}_train.out', ndmin=2)
        assert data.shape == (n_train, 9), (kind, data.shape)
    assert np.loadtxt(d / 'bec_train.out', ndmin=2).shape == (n_train, 18)
    # prediction mode writes no test-set outputs (bec_test.out neither), so no test term files
    assert not (d / 'bec_test.out').exists()
    assert not (d / 'bec_exp_test.out').exists() and not (d / 'bec_des_test.out').exists()


def test_terms_add_up_to_total(case):
    # print consistency only (des is defined as bec - exp); correctness comes from the FD tests
    d, _, _ = case
    bec = read(d / 'bec_train.out', 9)
    exp = read(d / 'bec_exp_train.out', 9)
    des = read(d / 'bec_des_train.out', 9)
    bound = PRINT_ABS + PRINT_REL * np.abs(bec)
    assert np.all(np.abs(exp + des - bec) <= bound)
    assert np.abs(exp).max() > 0.05 and np.abs(des).max() > 0.01  # not vacuous


def test_each_term_sums_to_zero_per_structure(case):
    d, mk, structs = case
    for kind in ('exp', 'des'):
        data = read(d / f'bec_{kind}_train.out', 9)
        for block in per_structure(data, structs):
            assert np.abs(block.sum(axis=0)).max() <= SUM_ABS, kind


def test_terms_against_finite_differences(tmp_path, case):
    d, mk, structs = case
    exp_file = per_structure(read(d / 'bec_exp_train.out', 9), structs)
    des_file = per_structure(read(d / 'bec_des_train.out', 9), structs)
    phi, sqrt_eps, rc_phi, _ = fd.read_model(str(d / 'nep.txt'), NT)
    assert abs(sqrt_eps - 1.0) > 0.01  # the scaling by sqrt(eps_inf) must be tested, not vacuous

    # h of the base and of the displaced structures from the same weights without charge_transfer
    # (q_noct = h - mean(h); a constant shift of h does not change P because sum_a V_a = 0)
    disp, index = [], {}
    for s, (pos, types, box) in enumerate(structs):
        for k in FD_ATOMS[s]:
            for alpha in range(3):
                for sign in (+1, -1, +2, -2):
                    p2 = pos.copy()
                    p2[k, alpha] += sign * DELTA
                    index[(s, k, alpha, sign)] = len(disp) + len(structs)
                    disp.append((p2, types, box))
    work = tmp_path / 'noct'
    setup(work, with_ct=False, test=None)
    mt.write_train_xyz(str(work / 'train.xyz'), mk, structs + disp)
    result = run_nep(work)
    assert result.returncode == 0, result.stdout[-500:] + result.stderr[-500:]
    h_all = read(work / 'charge_train.out', 1)[:, 0]
    sizes = [len(s[0]) for s in structs + disp]
    h = np.split(h_all, np.cumsum(sizes)[:-1])

    worst_exp = worst_des = 0.0
    for s, (pos, types, box) in enumerate(structs):
        for k in FD_ATOMS[s]:
            z_exp = np.zeros(9)
            z_tot = np.zeros(9)
            for alpha in range(3):
                p_exp = []
                for sign in (+1, -1):
                    p2 = pos.copy()
                    p2[k, alpha] += sign * DELTA_EXP
                    p_exp.append(fd.q_and_P(phi, rc_phi, p2, types, box, h[s], NT)[1])
                p_tot = {}
                for sign in (+1, -1, +2, -2):
                    i = index[(s, k, alpha, sign)]
                    p_tot[sign] = fd.q_and_P(phi, rc_phi, disp[i - len(structs)][0], types, box, h[i], NT)[1]
                for beta in range(3):
                    z_exp[3 * beta + alpha] = (p_exp[0][beta] - p_exp[1][beta]) / (2 * DELTA_EXP)
                    d1 = (p_tot[1][beta] - p_tot[-1][beta]) / (2 * DELTA)
                    d2 = (p_tot[2][beta] - p_tot[-2][beta]) / (4 * DELTA)
                    z_tot[3 * beta + alpha] = (4 * d1 - d2) / 3  # Richardson: removes the delta^2 term
            worst_exp = max(worst_exp, np.abs(exp_file[s][k] - sqrt_eps * z_exp).max())
            worst_des = max(worst_des, np.abs(des_file[s][k] - sqrt_eps * (z_tot - z_exp)).max())
    print('sqrt_eps =', sqrt_eps, ' max |Z| =', np.abs(exp_file[0]).max())
    print('max |exp - FD| =', worst_exp, ' max |des - FD| =', worst_des)
    assert worst_exp <= FD_EXP_ABS
    assert worst_des <= FD_DES_ABS


def test_existing_files_identical_with_keyword(tmp_path, case):
    d, _, _ = case
    off = tmp_path / 'off'
    setup(off)
    assert run_nep(off).returncode == 0
    # bec_train.out (Term A) and force_train.out are not reproducible bit for bit even from the
    # same binary on this GPU (float atomics; VER-0045 measured 4 different bec_train.out in 8
    # runs of the unmodified binary), so they are compared with a noise bound of 1e-5 relative to
    # the largest value (the 6-digit print); the other files byte for byte
    for name in ('charge_train', 'energy_train', 'virial_train', 'stress_train'):
        a, b = (off / f'{name}.out'), (d / f'{name}.out')
        assert a.exists() and b.exists(), name
        assert a.read_bytes() == b.read_bytes(), name
    for name in ('bec_train', 'force_train'):
        x, y = np.loadtxt(off / f'{name}.out', ndmin=2), np.loadtxt(d / f'{name}.out', ndmin=2)
        assert np.abs(x - y).max() <= 1e-5 * max(np.abs(x).max(), 1.0) + 1e-6, name
    assert not (off / 'bec_exp_train.out').exists()
    assert not (off / 'bec_des_train.out').exists()


def test_explicit_zero_is_default(tmp_path):
    setup(tmp_path, extra='output_bec_terms 0\n')
    assert run_nep(tmp_path).returncode == 0
    assert not (tmp_path / 'bec_exp_train.out').exists()


def rewrite_input(directory, drop=(), add=''):
    lines = [l for l in (directory / 'nep.in').read_text().splitlines()
             if not any(l.startswith(k) for k in drop)]
    (directory / 'nep.in').write_text('\n'.join(lines) + '\n' + add)


def strip_bec_labels(path):
    out = []
    for line in path.read_text().splitlines():
        if line.startswith('Lattice') or 'Lattice=' in line:
            line = line.replace(':bec:R:9', '')
        elif len(line.split()) > 1 and line.split()[0] in mt_symbols():
            line = ' '.join(line.split()[:7])
        out.append(line)
    path.write_text('\n'.join(out) + '\n')


def mt_symbols():
    return set(mt.load_mk().SYMBOLS)


REFUSALS = {
    'no-prediction': ('output_bec_terms 1\n', dict(drop=('prediction',)), 'requires prediction 1'),
    'no-bec-labels': ('output_bec_terms 1\n', dict(strip=True), 'BEC labels'),
    'not-charge-transfer': ('output_bec_terms 1\n', dict(drop=('charge_transfer',), plain=True),
                            'charge_transfer'),
    'bad-value': ('output_bec_terms 2\n', {}, 'output_bec_terms should be 0 or 1'),
    'not-integer': ('output_bec_terms x\n', {}, 'output_bec_terms should be an integer'),
    'no-value': ('output_bec_terms\n', {}, 'output_bec_terms should have 1 parameter'),
    'two-values': ('output_bec_terms 1 1\n', {}, 'output_bec_terms should have 1 parameter'),
    'repeated': ('output_bec_terms 1\noutput_bec_terms 1\n', {}, 'output_bec_terms should not be repeated'),
}


@pytest.mark.parametrize('key', list(REFUSALS))
def test_refusals(tmp_path, key):
    extra, opts, message = REFUSALS[key]
    setup(tmp_path, with_ct=not opts.get('plain', False), extra=extra)
    if opts.get('drop'):
        rewrite_input(tmp_path, drop=opts['drop'])
    if opts.get('strip'):
        strip_bec_labels(tmp_path / 'train.xyz')
        strip_bec_labels(tmp_path / 'test.xyz')
    result = run_nep(tmp_path)
    assert result.returncode != 0
    text = result.stdout + result.stderr
    assert 'output_bec_terms' in text and message in text, text[-400:]


def test_refused_for_charge_vdw_model(tmp_path):
    """qnep3_vdw cannot combine charge_vdw with charge_transfer: the keyword is an input error."""
    import test_nep_bec_loss_terms as loss  # small trainer inputs of DR-010 (BEC labels, 2 elements)

    loss.setup_case(tmp_path, [], 'charge_vdw 1')
    assert loss.run_nep(tmp_path).returncode == 0  # trains a tiny qnep3_vdw model (nep.txt)
    with open(tmp_path / 'nep.in', 'a') as handle:
        handle.write('prediction 1\noutput_bec_terms 1\n')
    result = loss.run_nep(tmp_path)
    assert result.returncode != 0
    text = result.stdout + result.stderr
    assert 'output_bec_terms is not supported for qnep3_vdw' in text, text[-400:]


@pytest.mark.parametrize('model', ['nep', 'nep_vdw', 'nep_spin'])
def test_unknown_keyword_for_other_models(tmp_path, model):
    setup(tmp_path, with_ct=False, extra='output_bec_terms 1\n')
    text = (tmp_path / 'nep.in').read_text().replace('model qnep2', 'model ' + model)
    (tmp_path / 'nep.in').write_text(text)
    result = run_nep(tmp_path)
    assert result.returncode != 0
    assert 'output_bec_terms is not supported by this model' in result.stdout + result.stderr
