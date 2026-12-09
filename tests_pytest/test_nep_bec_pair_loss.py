"""Checks of the BEC pair-difference loss of the qNEP training (DR-010 stage 2, keyword lambda_dz).

A pair is two structures of one file with the comment-line marks bec_pair=<id> and
bec_pair_sign=+ / bec_pair_sign=-. With the acoustic-sum-rule corrected BEC
Z~_i = Z_i - (1/N) sum_j Z_j (per structure and component, prediction and reference alike),
dZ_i = [Z~_i(+) - Z~_i(-)] / 2, and the loss term is lambda_dz * RMSE(dZ_pred - dZ_ref): the squared
error of a pair, summed over atoms and the 9 components, is divided by the number of atoms, each
pair counts 9 components. The float64 numpy reference below is independent of the CUDA kernel; the
training runs compare the loss.out column with it using the written bec_*.out files. Values in
loss.out carry 5 decimals, hence the absolute floor.
"""
import itertools
import subprocess

import numpy as np
import pytest

from conftest import NEP_EXECUTABLE

pytestmark = pytest.mark.fast

RTOL = 1e-5
ATOL = 1e-5  # loss.out prints 5 decimals


def asr(z):
    """Acoustic-sum-rule correction of an (N, 9) array: subtract the mean over the atoms."""
    z = np.asarray(z, dtype=np.float64)
    return z - z.mean(axis=0)


def bec_pair_rmse(pairs):
    """Float64 reference of the stage-2 loss term (before lambda_dz).

    pairs is a list of (pred_plus, pred_minus, ref_plus, ref_minus), each an (N, 9) array."""
    total = 0.0
    count = 0
    for pp, pm, rp, rm in pairs:
        dz_pred = 0.5 * (asr(pp) - asr(pm))
        dz_ref = 0.5 * (asr(rp) - asr(rm))
        total += np.sum((dz_pred - dz_ref) ** 2) / len(pp)
        count += 9
    return np.sqrt(total / count)


def test_reference_hand_value():
    """One pair of two atoms: pred(+) has Z=2 on atom 0 component 0, everything else is zero.
    ASR: Z~ = (1, -1) -> dZ_pred = (0.5, -0.5); dZ_ref = 0; error = (0.25 + 0.25) / 2 = 0.25;
    RMSE = sqrt(0.25 / 9) = 1/6."""
    pp = np.zeros((2, 9))
    pp[0, 0] = 2.0
    zero = np.zeros((2, 9))
    assert bec_pair_rmse([(pp, zero, zero, zero)]) == pytest.approx(1.0 / 6.0, rel=1e-14)


def test_reference_orientation_and_asr():
    rng = np.random.default_rng(3)
    shapes = [5, 3]
    pairs = [tuple(rng.normal(size=(n, 9)) for _ in range(4)) for n in shapes]
    base = bec_pair_rmse(pairs)
    # swapping + and - flips dZ of prediction and reference alike: the loss is unchanged
    swapped = [(pm, pp, rm, rp) for pp, pm, rp, rm in pairs]
    assert bec_pair_rmse(swapped) == pytest.approx(base, rel=1e-12)
    # a constant added to all Z of one structure is removed by the ASR correction
    shifted = [(pp + 0.7, pm, rp - 1.3, rm) for pp, pm, rp, rm in pairs]
    assert bec_pair_rmse(shifted) == pytest.approx(base, rel=1e-12)


# ---------------------------------------------------------------- training runs

SPECIES = ['H', 'O']
# element index of each atom, per pair (both structures of a pair share it)
PAIR_LAYOUTS = [
    [1, 0, 0, 1, 0, 0],
    [1, 0, 0],
    [0, 0, 1, 0, 1, 0],
    [1, 0, 0, 0],
]
SINGLE_LAYOUT = [0, 1, 0, 0]  # an unpaired structure


def write_pairs_xyz(path, rng, layouts, with_bec=True, marks=True, single=True, bec_scale=3.0):
    """Random pairs (8 A cubic periodic box). The - structure is the + structure with every atom
    displaced a little. Returns the structure layouts in file order and the BEC labels."""
    layout_list, becs, lines = [], [], []

    def add(layout, pos, comment_extra):
        n = len(layout)
        force = rng.normal(scale=0.5, size=(n, 3))
        bec = rng.normal(scale=bec_scale, size=(n, 9))
        props = 'species:S:1:pos:R:3:force:R:3' + (':bec:R:9' if with_bec else '')
        lines.append(str(n))
        lines.append(
            f'Lattice="8 0 0 0 8 0 0 0 8" energy={-0.1 * n + rng.normal(scale=0.1):.6f}'
            f' charge=0 Properties={props} pbc="T T T"' + comment_extra
        )
        for i, e in enumerate(layout):
            row = [SPECIES[e]] + [f'{x:.6f}' for x in pos[i]] + [f'{x:.6f}' for x in force[i]]
            if with_bec:
                row += [f'{x:.6f}' for x in bec[i]]
            lines.append(' '.join(row))
        layout_list.append(layout)
        becs.append(bec)

    for k, layout in enumerate(layouts):
        n = len(layout)
        pos = rng.uniform(0.0, 8.0, size=(n, 3))
        delta = rng.normal(scale=0.05, size=(n, 3))
        mark_p = f' bec_pair=p{k} bec_pair_sign=+' if marks else ''
        mark_m = f' bec_pair=p{k} bec_pair_sign=-' if marks else ''
        add(layout, pos + delta, mark_p)
        add(layout, pos - delta, mark_m)
    if single:
        add(SINGLE_LAYOUT, rng.uniform(0.0, 8.0, size=(len(SINGLE_LAYOUT), 3)), '')
    path.write_text('\n'.join(lines) + '\n')
    return layout_list, becs


def write_nep_in(directory, extra, model_lines=('charge_mode 2',), batch=1000, generation=30):
    text = '\n'.join(
        [
            'type 2 H O',
            *model_lines,
            'cutoff 4 3',
            'n_max 3 3',
            'basis_size 4 4',
            'l_max 3 0 0',
            'neuron 4',
            f'batch {batch}',
            'population 20',
            f'generation {generation}',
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


def read_pairs(path, layouts, include_single=True):
    """Pairs (pred+, pred-, ref+, ref-) from a bec_*.out written in file order: structures 2k and
    2k+1 form pair k (an unpaired structure may follow the pairs)."""
    data = np.loadtxt(path)
    blocks, start = [], 0
    for layout in layouts:
        n = len(layout)
        blocks.append((data[start : start + n, :9], data[start : start + n, 9:]))
        start += n
    assert start == len(data)
    pairs = []
    for k in range(len(layouts) // 2):
        (pp, rp), (pm, rm) = blocks[2 * k], blocks[2 * k + 1]
        pairs.append((pp, pm, rp, rm))
    return pairs


@pytest.fixture(
    params=['charge_mode 1', 'charge_mode 2', 'charge_vdw 1', 'charge_mode 2\ncharge_transfer 3.0']
)
def charge_model(request):
    return request.param


def setup_case(directory, extra, model_line, with_bec=True, batch=1000, test_pairs=2, single=True):
    rng = np.random.default_rng(11)
    train = write_pairs_xyz(directory / 'train.xyz', rng, PAIR_LAYOUTS, with_bec, single=single)
    test = write_pairs_xyz(directory / 'test.xyz', rng, PAIR_LAYOUTS[:test_pairs], with_bec,
                           single=False)
    # a different id set for the test pairs
    text = (directory / 'test.xyz').read_text().replace('bec_pair=p', 'bec_pair=t')
    (directory / 'test.xyz').write_text(text)
    write_nep_in(directory, extra, (model_line,) if model_line else (), batch=batch)
    return train[0], test[0]


def expand(layouts_of_pairs):
    out = []
    for layout in layouts_of_pairs:
        out += [layout, layout]
    return out


def check_loss_column(directory, weight_extra, model, batch=1000, check_train=True, single=True):
    train, test = setup_case(directory, weight_extra, model, batch=batch, single=single)
    result = run_nep(directory)
    assert result.returncode == 0, result.stdout[-500:] + result.stderr[-500:]
    training = result
    columns, rows = read_loss(directory)
    text = (directory / 'nep.in').read_text()
    (directory / 'nep.in').write_text(text + 'prediction 1\n')
    result = run_nep(directory)
    assert result.returncode == 0, result.stdout[-500:] + result.stderr[-500:]
    assert columns[-2:] == ['rmse_dz_train', 'rmse_dz_test']
    last = rows[-1]
    assert len(last) == len(columns)
    for name, layouts in (('train', train), ('test', test)):
        pairs = read_pairs(directory / f'bec_{name}.out', layouts)
        got = last[columns.index(f'rmse_dz_{name}')]
        if name == 'train' and not check_train:
            # loss.out reports one batch of the training set: it must be the RMSE of a subset of
            # whole pairs (a pair split over batches would give 0 or a value of no subset)
            train_batch = (got, pairs)
            continue
        expected = bec_pair_rmse(pairs)
        assert got == pytest.approx(expected, rel=RTOL, abs=ATOL), name
        assert expected > 0.0
    if not check_train:
        return (training.stdout,) + train_batch
    return training.stdout


@pytest.mark.parametrize('weight', ['0.7', '40'])
def test_loss_column_matches_numpy(tmp_path, charge_model, weight):
    check_loss_column(tmp_path, [f'lambda_dz {weight}'], charge_model)


def test_loss_column_after_stage1_column(tmp_path):
    """Both terms: the dz columns come after the z_dev columns; existing positions are kept."""
    train, test = setup_case(tmp_path, ['lambda_z_dev 1', 'lambda_dz 2'], 'charge_mode 2')
    assert run_nep(tmp_path).returncode == 0
    columns, rows = read_loss(tmp_path)
    assert columns[-4:] == ['rmse_z_dev_train', 'rmse_z_dev_test', 'rmse_dz_train', 'rmse_dz_test']
    assert len(rows[-1]) == len(columns)


@pytest.mark.parametrize('batch, pairs_per_batch', [(2, 1), (4, 2)])
def test_pairs_stay_together_in_small_batches(tmp_path, batch, pairs_per_batch):
    """With the batch smaller than the number of structures the pairs would be split without the
    grouping. loss.out reports one batch of the training set: its dz column must equal the numpy
    RMSE of some subset of whole pairs (a split pair would give 0); the test column covers the
    whole test set."""
    out, got, pairs = check_loss_column(
        tmp_path, ['lambda_dz 3'], 'charge_mode 2', batch=batch, check_train=False, single=False
    )
    assert 'Number of batches = 1\n' not in out
    candidates = [
        bec_pair_rmse(list(subset)) for subset in itertools.combinations(pairs, pairs_per_batch)
    ]
    assert min(abs(got - c) for c in candidates) <= ATOL + RTOL * got
    assert got > 0.0


def test_default_has_no_new_columns(tmp_path, charge_model):
    setup_case(tmp_path, [], charge_model)
    assert run_nep(tmp_path).returncode == 0
    columns, rows = read_loss(tmp_path)
    assert not any('dz' in c for c in columns)
    assert len(rows[-1]) == len(columns)
    # lambda_dz 0 is the same as the keyword being absent, and the marks are ignored
    other = tmp_path / 'zero'
    other.mkdir()
    setup_case(other, ['lambda_dz 0'], charge_model)
    assert run_nep(other).returncode == 0
    assert (other / 'loss.out').read_bytes() == (tmp_path / 'loss.out').read_bytes()
    assert (other / 'nep.txt').read_bytes() == (tmp_path / 'nep.txt').read_bytes()


def test_marks_ignored_without_keyword(tmp_path):
    """Malformed marks do not matter when lambda_dz is not positive."""
    setup_case(tmp_path, [], 'charge_mode 2')
    text = (tmp_path / 'train.xyz').read_text().replace('bec_pair_sign=-', 'bec_pair_sign=x', 1)
    (tmp_path / 'train.xyz').write_text(text)
    assert run_nep(tmp_path).returncode == 0


# ---------------------------------------------------------------- refusals

@pytest.mark.parametrize(
    'extra, with_bec, model',
    [
        (['lambda_dz'], True, 'charge_mode 2'),
        (['lambda_dz 1 2'], True, 'charge_mode 2'),
        (['lambda_dz -1'], True, 'charge_mode 2'),
        (['lambda_dz abc'], True, 'charge_mode 2'),
        (['lambda_dz nan'], True, 'charge_mode 2'),
        (['lambda_dz 1'], False, 'charge_mode 2'),
        (['lambda_dz 1'], True, ''),
        (['lambda_dz 1', 'lambda_d 1'], True, 'charge_mode 2'),
    ],
    ids=['no-value', 'two-values', 'negative', 'not-a-number', 'nan', 'no-bec-labels',
         'other-model', 'with-lambda_d'],
)
def test_keyword_refusals(tmp_path, extra, with_bec, model):
    setup_case(tmp_path, extra, model, with_bec)
    if extra[-1] == 'lambda_d 1':
        (tmp_path / 'ediff.in').write_text('# unused\n')
    result = run_nep(tmp_path)
    assert result.returncode != 0
    assert 'lambda_dz' in result.stdout + result.stderr


def edit_train(tmp_path, edit):
    setup_case(tmp_path, ['lambda_dz 1'], 'charge_mode 2')
    lines = (tmp_path / 'train.xyz').read_text().split('\n')
    edit(lines)
    (tmp_path / 'train.xyz').write_text('\n'.join(lines))
    result = run_nep(tmp_path)
    assert result.returncode != 0
    return result.stdout + result.stderr


def comment_lines(lines):
    """Indices of the comment lines of the structures of train.xyz."""
    out, i = [], 0
    while i < len(lines) and lines[i].strip():
        out.append(i + 1)
        i += int(lines[i]) + 2
    return out


def test_refusal_missing_partner(tmp_path):
    def edit(lines):
        c = comment_lines(lines)
        lines[c[1]] = lines[c[1]].replace('bec_pair=p0 bec_pair_sign=-', '')  # partner unmarked
    message = edit_train(tmp_path, edit)
    assert 'train.xyz' in message and 'line 2' in message and 'p0' in message


def test_refusal_duplicate_sign(tmp_path):
    def edit(lines):
        c = comment_lines(lines)
        lines[c[1]] = lines[c[1]].replace('bec_pair_sign=-', 'bec_pair_sign=+')
    message = edit_train(tmp_path, edit)
    assert 'train.xyz' in message and 'line' in message and 'p0' in message


def test_refusal_three_members(tmp_path):
    def edit(lines):
        c = comment_lines(lines)
        lines[c[-1]] += ' bec_pair=p0 bec_pair_sign=+'  # the unpaired structure joins pair p0
    message = edit_train(tmp_path, edit)
    assert 'train.xyz' in message and 'p0' in message


def test_refusal_atom_count_mismatch(tmp_path):
    def edit(lines):
        c = comment_lines(lines)
        # the - partner of p0 loses its mark; the unpaired 4-atom structure takes its place
        lines[c[1]] = lines[c[1]].replace(' bec_pair=p0 bec_pair_sign=-', '')
        lines[c[-1]] += ' bec_pair=p0 bec_pair_sign=-'
    message = edit_train(tmp_path, edit)
    assert 'train.xyz' in message and 'p0' in message


def test_refusal_type_mismatch(tmp_path):
    def edit(lines):
        c = comment_lines(lines)
        first = c[1] + 1  # first atom line of the - structure
        sp = lines[first].split()
        sp[0] = 'O' if sp[0] == 'H' else 'H'
        lines[first] = ' '.join(sp)
    message = edit_train(tmp_path, edit)
    assert 'train.xyz' in message and 'p0' in message


@pytest.mark.parametrize('bad', ['bec_pair_sign=x', 'bec_pair_sign=++', 'bec_pair_sign='])
def test_refusal_bad_sign(tmp_path, bad):
    def edit(lines):
        c = comment_lines(lines)
        lines[c[0]] = lines[c[0]].replace('bec_pair_sign=+', bad)
    message = edit_train(tmp_path, edit)
    assert 'train.xyz' in message and 'line 2' in message


def test_refusal_sign_without_id(tmp_path):
    def edit(lines):
        c = comment_lines(lines)
        lines[c[-1]] += ' bec_pair_sign=+'
    message = edit_train(tmp_path, edit)
    assert 'train.xyz' in message


def test_refusal_mark_without_bec_labels(tmp_path):
    """A pair mark on a structure that carries no BEC label (a file without the bec property)."""
    setup_case(tmp_path, ['lambda_dz 1'], 'charge_mode 2')
    rng = np.random.default_rng(1)
    write_pairs_xyz(tmp_path / 'test.xyz', rng, PAIR_LAYOUTS[:1], with_bec=False, single=False)
    result = run_nep(tmp_path)
    assert result.returncode != 0
    assert 'test.xyz' in result.stdout + result.stderr


def test_refusal_pair_split_over_train_and_test(tmp_path):
    setup_case(tmp_path, ['lambda_dz 1'], 'charge_mode 2')
    text = (tmp_path / 'test.xyz').read_text().replace('bec_pair=t0', 'bec_pair=p0')
    (tmp_path / 'test.xyz').write_text(text)
    result = run_nep(tmp_path)
    assert result.returncode != 0
    assert 'test.xyz' in result.stdout + result.stderr


def test_refusal_no_pair_in_train(tmp_path):
    setup_case(tmp_path, ['lambda_dz 1'], 'charge_mode 2')
    text = (tmp_path / 'train.xyz').read_text()
    for k in range(4):
        text = text.replace(f' bec_pair=p{k} bec_pair_sign=+', '').replace(
            f' bec_pair=p{k} bec_pair_sign=-', '')
    (tmp_path / 'train.xyz').write_text(text)
    result = run_nep(tmp_path)
    assert result.returncode != 0
    assert 'lambda_dz' in result.stdout + result.stderr
