"""Checks of the BEC deviation loss of the qNEP training (DR-010 stage 1, keyword lambda_z_dev).

The deviation of a BEC is its value minus the mean over the atoms of the same element in the
same structure. The loss term is lambda_z_dev * RMSE(dev_pred - dev_ref), reduced like the RMSE of
the BEC (squared error per structure divided by the number of atoms, 9 components per structure).
Elements with one atom in a structure contribute nothing. The float64 numpy reference below is
independent of the CUDA kernel; the training runs compare the loss.out column with it using the
written bec_*.out files. Values in loss.out carry 5 decimals, hence the absolute floor.
"""
import subprocess

import numpy as np
import pytest

from conftest import NEP_EXECUTABLE

pytestmark = pytest.mark.fast

RTOL = 1e-5
ATOL = 1e-5  # loss.out prints 5 decimals


def bec_dev_rmse(types, pred, ref):
    """Float64 reference of the stage-1 loss term (before lambda_z_dev).

    types, pred, ref are lists with one entry per structure: integer array (Na), and two arrays
    (Na, 9). Single-atom elements add nothing, but the structure still counts 9 components."""
    total = 0.0
    count = 0
    for t, p, r in zip(types, pred, ref):
        t = np.asarray(t)
        p = np.asarray(p, dtype=np.float64)
        r = np.asarray(r, dtype=np.float64)
        error = 0.0
        for element in np.unique(t):
            mask = t == element
            if mask.sum() < 2:
                continue
            dev_p = p[mask] - p[mask].mean(axis=0)
            dev_r = r[mask] - r[mask].mean(axis=0)
            error += np.sum((dev_p - dev_r) ** 2)
        total += error / len(t)
        count += 9
    return np.sqrt(total / count)


def test_reference_hand_value():
    """Two structures, two elements; one element has a single atom in the second structure."""
    types = [[0, 0, 1], [0, 1, 1]]
    ref = [np.zeros((3, 9)), np.zeros((3, 9))]
    pred = [np.zeros((3, 9)), np.zeros((3, 9))]
    pred[0][0, 0] = 1.0  # atoms 0,1 of element 0: dev = +-0.5 -> error 0.5
    pred[1][0, 0] = 5.0  # element 0 has one atom: ignored
    pred[1][1, 3] = 2.0  # atoms 1,2 of element 1: dev = +-1 -> error 2
    expected = np.sqrt((0.5 / 3 + 2.0 / 3) / 18)
    assert bec_dev_rmse(types, pred, ref) == pytest.approx(expected, rel=1e-14)


def test_reference_invariances():
    """Adding a constant per element to the prediction does not change the loss."""
    rng = np.random.default_rng(3)
    types = [[0, 0, 1, 1, 1], [1, 0, 0]]
    pred = [rng.normal(size=(5, 9)), rng.normal(size=(3, 9))]
    ref = [rng.normal(size=(5, 9)), rng.normal(size=(3, 9))]
    base = bec_dev_rmse(types, pred, ref)
    shifted = [p + np.where(np.array(t)[:, None] == 0, 0.7, -1.3) for t, p in zip(types, pred)]
    assert bec_dev_rmse(types, shifted, ref) == pytest.approx(base, rel=1e-12)


# ---------------------------------------------------------------- training runs

SPECIES = ['H', 'O']
# element index of each atom of the structures; "O" is a single atom in the second and
# the third structure (the third has two single-atom elements)
LAYOUTS = [
    [1, 0, 0, 1, 0, 0],
    [1, 0, 0],
    [1, 0],
    [0, 0, 1, 0, 1, 0],
    [1, 0, 0, 0],
    [0, 1, 0, 0, 0, 1, 0],
]


def write_xyz(path, rng, layouts, with_bec, bec_scale=3.0):
    """Random structures (8 A cubic periodic box); returns types and reference BEC lists."""
    types, becs = [], []
    lines = []
    for layout in layouts:
        n = len(layout)
        pos = rng.uniform(0.0, 8.0, size=(n, 3))
        force = rng.normal(scale=0.5, size=(n, 3))
        bec = rng.normal(scale=bec_scale, size=(n, 9))
        props = 'species:S:1:pos:R:3:force:R:3' + (':bec:R:9' if with_bec else '')
        lines.append(str(n))
        lines.append(
            f'Lattice="8 0 0 0 8 0 0 0 8" energy={-0.1 * n + rng.normal(scale=0.1):.6f}'
            f' charge=0 Properties={props} pbc="T T T"'
        )
        for i, e in enumerate(layout):
            row = [SPECIES[e]] + [f'{x:.6f}' for x in pos[i]] + [f'{x:.6f}' for x in force[i]]
            if with_bec:
                row += [f'{x:.6f}' for x in bec[i]]
            lines.append(' '.join(row))
        types.append(layout)
        becs.append(bec)
    path.write_text('\n'.join(lines) + '\n')
    return types, becs


def write_nep_in(directory, extra, model_lines=('charge_mode 2',)):
    text = '\n'.join(
        [
            'type 2 H O',
            *model_lines,
            'cutoff 4 3',
            'n_max 3 3',
            'basis_size 4 4',
            'l_max 3 0 0',
            'neuron 4',
            'batch 1000',
            'population 20',
            'generation 30',
            'output_interval 10',
            'seed 5',
            *extra,
        ]
    )
    (directory / 'nep.in').write_text(text + '\n')


def run_nep(directory):
    return subprocess.run([str(NEP_EXECUTABLE)], cwd=directory, capture_output=True, text=True)


def read_loss(directory):
    columns = None
    rows = []
    for line in (directory / 'loss.out').read_text().splitlines():
        if line.startswith('# columns'):
            columns = line.split()[2:]
        elif not line.startswith('#') and line.strip():
            rows.append([float(v) for v in line.split()])
    return columns, rows


def read_pred(path, layouts):
    data = np.loadtxt(path)
    pred, ref, start = [], [], 0
    for layout in layouts:
        n = len(layout)
        pred.append(data[start : start + n, :9])
        ref.append(data[start : start + n, 9:])
        start += n
    assert start == len(data)
    return pred, ref


@pytest.fixture(params=['charge_mode 1', 'charge_mode 2', 'charge_vdw 1', 'charge_mode 2\ncharge_transfer 3.0'])
def charge_model(request):
    return request.param


def setup_case(directory, extra, model_line, with_bec=True):
    rng = np.random.default_rng(11)
    train = LAYOUTS[:4]
    test = LAYOUTS[4:]
    write_xyz(directory / 'train.xyz', rng, train, with_bec)
    write_xyz(directory / 'test.xyz', rng, test, with_bec)
    write_nep_in(directory, extra, (model_line,) if model_line else ())
    return train, test


@pytest.mark.parametrize('weight', ['0.7', '3'])
def test_loss_column_matches_numpy(tmp_path, charge_model, weight):
    train, test = setup_case(tmp_path, [f'lambda_z_dev {weight}'], charge_model)
    result = run_nep(tmp_path)
    assert result.returncode == 0, result.stdout[-500:] + result.stderr[-500:]
    columns, rows = read_loss(tmp_path)
    # train predictions of the final model (nep.txt) come from a prediction run
    text = (tmp_path / 'nep.in').read_text()
    (tmp_path / 'nep.in').write_text(text + 'prediction 1\n')
    result = run_nep(tmp_path)
    assert result.returncode == 0, result.stdout[-500:] + result.stderr[-500:]
    assert columns[-2:] == ['rmse_z_dev_train', 'rmse_z_dev_test']
    assert columns[:2] == ['generation', 'total']
    last = rows[-1]
    assert len(last) == len(columns)
    for name, layouts in (('train', train), ('test', test)):
        pred, ref = read_pred(tmp_path / f'bec_{name}.out', layouts)
        expected = bec_dev_rmse(layouts, pred, ref)
        got = last[columns.index(f'rmse_z_dev_{name}')]
        assert got == pytest.approx(expected, rel=RTOL, abs=ATOL), name


def test_default_has_no_new_columns(tmp_path, charge_model):
    setup_case(tmp_path, [], charge_model)
    assert run_nep(tmp_path).returncode == 0
    columns, rows = read_loss(tmp_path)
    assert not any('z_dev' in c for c in columns)
    assert len(rows[-1]) == len(columns)
    # lambda_z_dev 0 is the same as the keyword being absent
    other = tmp_path / 'zero'
    other.mkdir()
    setup_case(other, ['lambda_z_dev 0'], charge_model)
    assert run_nep(other).returncode == 0
    assert (other / 'loss.out').read_bytes() == (tmp_path / 'loss.out').read_bytes()
    assert (other / 'nep.txt').read_bytes() == (tmp_path / 'nep.txt').read_bytes()


@pytest.mark.parametrize(
    'extra, with_bec, model',
    [
        (['lambda_z_dev'], True, 'charge_mode 2'),
        (['lambda_z_dev 1 2'], True, 'charge_mode 2'),
        (['lambda_z_dev -1'], True, 'charge_mode 2'),
        (['lambda_z_dev abc'], True, 'charge_mode 2'),
        (['lambda_z_dev nan'], True, 'charge_mode 2'),
        (['lambda_z_dev 1'], False, 'charge_mode 2'),
        (['lambda_z_dev 1'], True, ''),
    ],
    ids=['no-value', 'two-values', 'negative', 'not-a-number', 'nan', 'no-bec-labels', 'other-model'],
)
def test_refusals(tmp_path, extra, with_bec, model):
    setup_case(tmp_path, extra, model, with_bec)
    result = run_nep(tmp_path)
    assert result.returncode != 0
    assert 'lambda_z_dev' in result.stdout + result.stderr
