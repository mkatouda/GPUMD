"""`bec_model` keyword: BEC for add_efield / compute_dpdt / dump_xyz taken from separate qNEP model(s)
(DR-012 stage (a), ADR-0012, DES-0008).

Synthetic random-weight charge_transfer qNEP models (VER-0032 make_ct_model.py), Na/Cl structures.
AC-1: without `bec_model` the outputs are byte-identical to a baseline gpumd (env GPUMD_BASELINE_EXE,
      built from b64adf1f with the same flags; the test is skipped if it is not set).
AC-2: `potential s2` + `bec_model s2` equals `potential s2` alone to 1e-6 relative.
BEC/force checks: the BEC of a run with `potential A` + `bec_model B` equals that of `potential B`;
      two models are averaged; the field force is Zbar E; a plain NEP potential works as `potential`.
AC-7: every R1/R4/R5 refusal names `bec_model`.
"""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from conftest import FIXTURES_DIR, GPUMD_EXECUTABLE, REPO_ROOT

pytestmark = pytest.mark.fast

SCRIPTS = REPO_ROOT / 'specs' / 'verification'
if not (SCRIPTS / 'VER-0034-qnep-charge-transfer-forces-gpu' / 'scripts' / 'ct_forces_fd.py').exists():
    pytest.skip('VER-0032/0034 scripts not present', allow_module_level=True)
sys.path.insert(0, str(SCRIPTS / 'VER-0034-qnep-charge-transfer-forces-gpu' / 'scripts'))
sys.path.insert(0, str(SCRIPTS / 'VER-0032-qnep-charge-transfer-gpu' / 'scripts'))
import ct_forces_fd as fd  # noqa: E402
import make_ct_model as mk  # noqa: E402

EXE = str(GPUMD_EXECUTABLE)
BASELINE = os.environ.get('GPUMD_BASELINE_EXE')
E_FIELD = [0.3, -0.2, 0.5]
RC = 4.0
STRUCTURES = ['thin_n12_L7.5', 'thick_n45_L14']  # small-box and large-box kernels


def _model(seed, with_ct=True):
    return mk.make_model_text(seed, RC, 3.5, RC, with_ct, 2, 2)


def _structure(name):
    idx, (_, n, box) = next((i, s) for i, s in enumerate(mk.STRUCTURES) if s[0] == name)
    pos, types = mk.make_structure(n, box, 100 + idx, nt=2)
    return pos, types, np.eye(3) * box


def _run(exe, work, tag, files, potential, bec_models=(), efield=E_FIELD, structure=STRUCTURES[0],
         steps=5, dt=0.5, pre='', post='', xyz_pbc=None, quantities='force velocity bec', check=True, struct=None):
    """files: dict name -> text. Returns (directory, returncode, stdout+stderr)."""
    d = os.path.join(work, tag)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for name, text in files.items():
        with open(os.path.join(d, name), 'w') as f:
            f.write(text)
    pos, types, lat = struct if struct is not None else _structure(structure)
    fd.write_xyz(os.path.join(d, 'model.xyz'), pos, types, lat, group=True)
    if xyz_pbc is not None:
        text = open(os.path.join(d, 'model.xyz')).read().replace('pbc="T T T"', 'pbc="%s"' % xyz_pbc)
        open(os.path.join(d, 'model.xyz'), 'w').write(text)
    lines = [pre, 'potential %s' % potential]
    if bec_models:
        lines.append('bec_model ' + ' '.join(bec_models))
    lines += ['kspace ewald', 'ensemble nve', 'time_step %g' % dt]
    if efield is not None:
        lines.append('add_efield 0 0 %.15g %.15g %.15g bec' % tuple(efield))
    lines += ['compute_dpdt 1', 'dump_xyz 1 d.xyz precision double ' + quantities, 'dump_thermo 1', 'velocity 300 seed 7', post,
              'run %d' % steps]
    open(os.path.join(d, 'run.in'), 'w').write('\n'.join(lines) + '\n')
    r = subprocess.run([exe], cwd=d, capture_output=True, text=True)
    out = r.stdout + r.stderr
    if check and r.returncode != 0:
        raise RuntimeError('gpumd failed in %s:\n%s' % (d, out[-1500:]))
    return d, r.returncode, out


def _read_xyz_frames(path):
    lines = open(path).read().split('\n')
    n = int(lines[0])
    frames = []
    for k in range(len(lines) // (n + 2)):
        head = lines[k * (n + 2) + 1]
        props = head.split('Properties=')[1].split()[0].split(':')
        col, c = {}, 0
        for i in range(0, len(props), 3):
            col[props[i]] = (c, int(props[i + 2]))
            c += int(props[i + 2])
        rows = [l.split() for l in lines[k * (n + 2) + 2:k * (n + 2) + 2 + n]]
        frame = {}
        for name, (c0, w) in col.items():
            if name != 'species':
                frame[name] = np.array([[float(x) for x in r[c0:c0 + w]] for r in rows])
        frames.append(frame)
    return frames


def _read_dpdt(path):
    return np.array([[float(x) for x in l.split()] for l in open(path).read().split('\n')
                     if l.strip() and not l.startswith('#')])


def _rel(a, b):
    """max |a - b| / max |a| (0 if a is identically 0)."""
    scale = np.max(np.abs(a))
    return float(np.max(np.abs(a - b)) / scale) if scale > 0 else float(np.max(np.abs(a - b)))


def _same_bytes(d1, d2, names=('d.xyz', 'dpdt.out', 'thermo.out')):
    return {n: open(os.path.join(d1, n), 'rb').read() == open(os.path.join(d2, n), 'rb').read()
            for n in names}


# ---------------------------------------------------------------------------------------------
# AC-1
# ---------------------------------------------------------------------------------------------
@pytest.mark.skipif(not BASELINE, reason='GPUMD_BASELINE_EXE (gpumd built from b64adf1f) not set')
@pytest.mark.parametrize('structure', STRUCTURES)
def test_ac1_without_bec_model_is_byte_identical_to_baseline(tmp_path, structure):
    """The most frequent output (d.xyz, dpdt.out, thermo.out) of 7 runs of the candidate equals that of 7 runs
    of the baseline byte for byte. A single run of the large-box case is not reproducible in about 10 %
    of the runs for EITHER binary (float atomicAdd order; 24 runs: baseline 22 identical + 2 variants,
    candidate 20 identical + 4 variants, the common output is the same), so a one-to-one comparison of single
    runs would be flaky; the modal output is stable."""
    import collections
    import hashlib

    def modal(exe, tag):
        files = {'s2.txt': _model(1)}
        c = collections.Counter()
        for i in range(7):
            d, _, _ = _run(exe, str(tmp_path), tag, files, 's2.txt', structure=structure)
            c[tuple(hashlib.md5(open(os.path.join(d, n), 'rb').read()).hexdigest() for n in
                    ('d.xyz', 'dpdt.out', 'thermo.out'))] += 1
        return c.most_common(1)[0], len(c)

    (hb, nb), kb = modal(BASELINE, 'base')
    (hc, nc), kc = modal(EXE, 'cand')
    print('AC-1 %s: baseline modal output %d/7 (%d distinct), candidate %d/7 (%d distinct)' % (
        structure, nb, kb, nc, kc))
    assert hb == hc
    assert nb >= 4 and nc >= 4


# ---------------------------------------------------------------------------------------------
# AC-2 and BEC value / force / current checks
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize('structure', STRUCTURES)
def test_ac2_same_model_as_potential_and_bec_model(tmp_path, structure):
    files = {'s2.txt': _model(1)}
    d0, _, _ = _run(EXE, str(tmp_path), 'plain', files, 's2.txt', structure=structure)
    d1, _, _ = _run(EXE, str(tmp_path), 'bec', files, 's2.txt', ['s2.txt'], structure=structure)
    f0, f1 = _read_xyz_frames(os.path.join(d0, 'd.xyz')), _read_xyz_frames(os.path.join(d1, 'd.xyz'))
    assert len(f0) == len(f1) == 5
    worst = 0.0
    for a, b in zip(f0, f1):
        for key in ('pos', 'forces', 'vel', 'bec'):
            worst = max(worst, _rel(a[key], b[key]))
    p0, p1 = _read_dpdt(os.path.join(d0, 'dpdt.out')), _read_dpdt(os.path.join(d1, 'dpdt.out'))
    worst = max(worst, _rel(p0[:, 1:], p1[:, 1:]))
    print('AC-2 %s: max relative difference %.3g; bytes identical %s' % (
        structure, worst, _same_bytes(d0, d1)))
    assert worst <= 1e-6


@pytest.mark.parametrize('structure', STRUCTURES)
def test_bec_of_bec_model_replaces_that_of_potential(tmp_path, structure):
    """potential s1 + bec_model s2 gives the BEC and current of s2, the dynamics of s1 (no field)."""
    files = {'s1.txt': _model(1), 's2.txt': _model(2)}
    kw = dict(efield=None, steps=1, dt=0, structure=structure)
    d_b, _, _ = _run(EXE, str(tmp_path), 'only_bec_model_source', files, 's2.txt', **kw)
    d_m, _, _ = _run(EXE, str(tmp_path), 'mixed', files, 's1.txt', ['s2.txt'], **kw)
    d_p, _, _ = _run(EXE, str(tmp_path), 'only_potential', files, 's1.txt', **kw)
    fb, fm, fp = (_read_xyz_frames(os.path.join(d, 'd.xyz'))[0] for d in (d_b, d_m, d_p))
    assert _rel(fb['bec'], fm['bec']) <= 1e-6
    assert _rel(fp['bec'], fm['bec']) > 1e-2  # non-vacuous: the two models have different BEC
    # R3: forces/velocities/energy are those of `potential` alone, byte for byte
    for key in ('forces', 'pos'):
        assert np.array_equal(fp[key], fm[key])
    assert open(os.path.join(d_p, 'thermo.out')).read() == open(os.path.join(d_m, 'thermo.out')).read()
    # dP/dt = sum_k Zbar_k^T v_k from the dumped BEC and velocity (AC-5 on the same frame)
    # dP/dt_a = sum_k sum_c bec[k, 3a + c] v_kc (compute_dpdt kernel), from the dumped BEC and velocity
    z = fm['bec'].reshape(-1, 3, 3)
    dpdt = np.einsum('kac,kc->a', z, fm['vel'])
    p = _read_dpdt(os.path.join(d_m, 'dpdt.out'))[0, 1:4]
    assert np.max(np.abs(p)) > 1e-6
    assert np.max(np.abs(dpdt - p)) <= 1e-5 * np.max(np.abs(p)) + 5e-6 * np.max(np.abs(p))


@pytest.mark.parametrize('structure', STRUCTURES)
def test_two_models_are_averaged(tmp_path, structure):
    files = {'s1.txt': _model(1), 's2.txt': _model(2), 's3.txt': _model(3)}
    kw = dict(efield=None, steps=1, dt=0, structure=structure)
    b = [_read_xyz_frames(os.path.join(_run(EXE, str(tmp_path), 'p%d' % s, files, 's%d.txt' % s, **kw)[0],
                                       'd.xyz'))[0]['bec'] for s in (2, 3)]
    avg = _read_xyz_frames(os.path.join(
        _run(EXE, str(tmp_path), 'avg', files, 's1.txt', ['s2.txt', 's3.txt'], **kw)[0], 'd.xyz'))[0]['bec']
    assert _rel(0.5 * (b[0] + b[1]), avg) <= 1e-5
    assert _rel(b[0], avg) > 1e-2


@pytest.mark.parametrize('structure', STRUCTURES)
def test_field_force_is_zbar_dot_E(tmp_path, structure):
    """force(E) - force(0) = Zbar E with Zbar of the bec_model (potential != bec_model)."""
    files = {'s1.txt': _model(1), 's2.txt': _model(2)}
    kw = dict(steps=1, dt=0, structure=structure)
    dE, _, _ = _run(EXE, str(tmp_path), 'E', files, 's1.txt', ['s2.txt'], efield=E_FIELD, **kw)
    d0, _, _ = _run(EXE, str(tmp_path), 'E0', files, 's1.txt', ['s2.txt'], efield=[0, 0, 0], **kw)
    fe = _read_xyz_frames(os.path.join(dE, 'd.xyz'))[0]
    f0 = _read_xyz_frames(os.path.join(d0, 'd.xyz'))[0]
    z = fe['bec'].reshape(-1, 3, 3)  # [k, beta, alpha]
    expected = np.einsum('kba,b->ka', z, np.array(E_FIELD))
    got = fe['forces'] - f0['forces']
    assert np.max(np.abs(expected)) > 1e-3
    assert np.max(np.abs(got - expected)) <= 1e-5 * np.max(np.abs(expected)) + 1e-7


def test_plain_nep_potential_with_bec_model(tmp_path):
    """A non-qNEP potential is allowed (R4): add_efield bec / compute_dpdt / dump bec use the bec_model."""
    nep = open(str(FIXTURES_DIR / 'models' / 'nep_water.txt')).read().replace('nep 2 O H', 'nep 2 Na Cl', 1)
    files = {'nep.txt': nep, 's2.txt': _model(2)}
    kw = dict(steps=1, dt=0)
    dE, _, out = _run(EXE, str(tmp_path), 'E', files, 'nep.txt', ['s2.txt'], efield=E_FIELD, **kw)
    d0, _, _ = _run(EXE, str(tmp_path), 'E0', files, 'nep.txt', ['s2.txt'], efield=[0, 0, 0], **kw)
    dref, _, _ = _run(EXE, str(tmp_path), 'ref', {'s2.txt': _model(2)}, 's2.txt', efield=None, **kw)
    fe = _read_xyz_frames(os.path.join(dE, 'd.xyz'))[0]
    f0 = _read_xyz_frames(os.path.join(d0, 'd.xyz'))[0]
    fr = _read_xyz_frames(os.path.join(dref, 'd.xyz'))[0]
    assert _rel(fr['bec'], fe['bec']) <= 1e-6
    expected = np.einsum('kba,b->ka', fe['bec'].reshape(-1, 3, 3), np.array(E_FIELD))
    got = fe['forces'] - f0['forces']
    assert np.max(np.abs(got - expected)) <= 1e-5 * np.max(np.abs(expected)) + 1e-7


def test_without_bec_model_non_qnep_still_refuses_bec(tmp_path):
    """R6: the existing error is unchanged."""
    nep = open(str(FIXTURES_DIR / 'models' / 'nep_water.txt')).read().replace('nep 2 O H', 'nep 2 Na Cl', 1)
    _, rc, out = _run(EXE, str(tmp_path), 'refuse', {'nep.txt': nep}, 'nep.txt', check=False)
    assert rc != 0 and 'Cannot use bec for non-qNEP models' in out or 'compute_dpdt' in out


# ---------------------------------------------------------------------------------------------
# AC-7 refusals (R1, R4, R5); every message names bec_model
# ---------------------------------------------------------------------------------------------
def _expect_refusal(tmp_path, tag, files, bec_models, potential='s2.txt', pre='', post='', **kw):
    _, rc, out = _run(EXE, str(tmp_path), tag, files, potential, bec_models, check=False, pre=pre,
                      post=post, **kw)
    assert rc != 0, out[-500:]
    assert 'bec_model' in out, out[-500:]
    return out


def test_refuse_no_file(tmp_path):
    d = _run(EXE, str(tmp_path), 'nofile', {'s2.txt': _model(1)}, 's2.txt', [], check=False)[0]
    open(os.path.join(d, 'run.in'), 'w').write(
        'potential s2.txt\nbec_model\nkspace ewald\nensemble nve\ntime_step 0.5\nrun 1\n')
    r = subprocess.run([EXE], cwd=d, capture_output=True, text=True)
    assert r.returncode != 0 and 'bec_model' in r.stdout + r.stderr


def test_refuse_before_potential(tmp_path):
    d = _run(EXE, str(tmp_path), 'early', {'s2.txt': _model(1)}, 's2.txt', [], check=False)[0]
    open(os.path.join(d, 'run.in'), 'w').write(
        'bec_model s2.txt\npotential s2.txt\nkspace ewald\nensemble nve\ntime_step 0.5\nrun 1\n')
    r = subprocess.run([EXE], cwd=d, capture_output=True, text=True)
    assert r.returncode != 0 and 'bec_model' in r.stdout + r.stderr


def test_refuse_repeated_keyword(tmp_path):
    _expect_refusal(tmp_path, 'twice', {'s2.txt': _model(1)}, ['s2.txt'], pre='',
                    post='bec_model s2.txt', efield=None)


def test_refuse_unreadable_file(tmp_path):
    out = _expect_refusal(tmp_path, 'missing', {'s2.txt': _model(1)}, ['no_such_file.txt'])
    assert 'no_such_file.txt' in out


def test_refuse_non_charge_transfer_model(tmp_path):
    files = {'s2.txt': _model(1), 'plain.txt': _model(1, with_ct=False)}
    out = _expect_refusal(tmp_path, 'noct', files, ['plain.txt'])
    assert 'plain.txt' in out


def test_refuse_type_list_mismatch(tmp_path):
    swapped = _model(1).replace('nep 2 Na Cl', 'nep 2 Cl Na', 1)
    out = _expect_refusal(tmp_path, 'swapped', {'s2.txt': _model(1), 'swapped.txt': swapped}, ['swapped.txt'])
    assert 'swapped.txt' in out


def test_refuse_number_of_types_mismatch(tmp_path):
    three = mk.make_model_text(1, RC, 3.5, RC, True, 3, 2)
    out = _expect_refusal(tmp_path, 'three', {'s2.txt': _model(1), 'three.txt': three}, ['three.txt'])
    assert 'three.txt' in out


def test_refuse_second_model_mismatch(tmp_path):
    swapped = _model(2).replace('nep 2 Na Cl', 'nep 2 Cl Na', 1)
    out = _expect_refusal(tmp_path, 'second', {'s2.txt': _model(1), 'ok.txt': _model(2), 'bad.txt': swapped},
                          ['ok.txt', 'bad.txt'])
    assert 'bad.txt' in out


def test_refuse_non_periodic(tmp_path):
    _expect_refusal(tmp_path, 'open', {'s2.txt': _model(1)}, ['s2.txt'], xyz_pbc='T T F', efield=None,
                    quantities='force')


def test_refuse_after_first_run(tmp_path):
    d = _run(EXE, str(tmp_path), 'late', {'s2.txt': _model(1)}, 's2.txt', [], check=False)[0]
    open(os.path.join(d, 'run.in'), 'w').write(
        'potential s2.txt\nkspace ewald\nensemble nve\ntime_step 0.5\nrun 1\nbec_model s2.txt\nrun 1\n')
    r = subprocess.run([EXE], cwd=d, capture_output=True, text=True)
    assert r.returncode != 0 and 'bec_model' in r.stdout + r.stderr


def test_refuse_multi_replica(tmp_path):
    d = _run(EXE, str(tmp_path), 'replica', {'s2.txt': _model(1)}, 's2.txt', [], check=False)[0]
    open(os.path.join(d, 'run.in'), 'w').write(
        'potential s2.txt\nbec_model s2.txt\nmulti_replica remd 2 300 400\n'
        'ensemble nve\ntime_step 0.5\nrun 1\n')
    r = subprocess.run([EXE], cwd=d, capture_output=True, text=True)
    assert r.returncode != 0 and 'bec_model' in r.stdout + r.stderr


# ---------------------------------------------------------------------------------------------
# Stage 2: the requester's real models (read-only inputs in GPUMD-polymer-apps), 248 atoms (slow)
# ---------------------------------------------------------------------------------------------
APPS = next((q / 'GPUMD-polymer-apps' for q in REPO_ROOT.parents if (q / 'GPUMD-polymer-apps').is_dir()),
            REPO_ROOT / 'GPUMD-polymer-apps')
_S5 = APPS / 'outputs' / 'S-005-ptfe-qnep-prototype'
REAL = {
    'm2c': (_S5 / 'amor_bec' / 'm2c' / 'train' / 'nep.txt', 'e012e0c930ad9ab4'),
    's2': (APPS / 'models' / 'ptfe-qnep' / 'nep_s2.txt', '21d7a1b525ec6f8a'),
    'c1': (_S5 / 'amor_bec' / 'c' / 'all_s1' / 'nep.txt', 'dc49ecbf27f77885'),
    'c2': (_S5 / 'amor_bec' / 'c' / 'all_s2' / 'nep.txt', '1777d5b36998dc2e'),
    'xyz': (_S5 / 'retest' / 'jdecomp_amor' / 's2_sd301' / 'model.xyz', '9c2cc1785cafaece'),
}
NEP_EXE = str(REPO_ROOT / 'src' / 'nep')


def _real_available():
    import hashlib
    for path, sha in REAL.values():
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()[:16] != sha:
            return False
    return True


real = pytest.mark.skipif(not _real_available(), reason='requester models (GPUMD-polymer-apps) absent or changed')
slow_real = [pytest.mark.slow, real]
NEP_IN = """type 2 C F
model qnep2
cutoff 6 5
n_max 4 4
basis_size 8 8
l_max 4 2 1
neuron 80
charge_transfer 6
prediction 1
"""


def _run_real(work, tag, potential, bec_models=(), efield=None, steps=1, dt=0.0, quantities='bec velocity',
              dftd3=True, extra=''):
    d = os.path.join(work, tag)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    shutil.copy(REAL['xyz'][0], os.path.join(d, 'model.xyz'))
    names = {}
    for key in ['m2c', 's2', 'c1', 'c2']:
        shutil.copy(REAL[key][0], os.path.join(d, key + '.txt'))
    lines = ['potential %s.txt' % potential]
    if bec_models:
        lines.append('bec_model ' + ' '.join(m + '.txt' for m in bec_models))
    if dftd3:
        lines.append('dftd3 pbe 15 12 zero')
    lines += ['velocity 300 seed 301', 'time_step %g' % dt, 'ensemble nve']
    if efield is not None:
        lines.append('add_efield 0 0 %.15g %.15g %.15g bec' % tuple(efield))
    if not bec_models and potential == 'm2c':  # plain NEP alone has no BEC (R6)
        lines += ['dump_xyz 1 d.xyz precision double force velocity', 'dump_thermo 1', extra, 'run %d' % steps]
    else:
        lines += ['compute_dpdt 1', 'dump_xyz 1 d.xyz precision double force ' + quantities, 'dump_thermo 1',
                  extra, 'run %d' % steps]
    open(os.path.join(d, 'run.in'), 'w').write('\n'.join(lines) + '\n')
    r = subprocess.run([EXE], cwd=d, capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]
    return d, r.stdout


def _nep_bec(work, key):
    """bec (first nine columns of bec_train.out) of `nep` prediction 1 for the 248-atom structure."""
    d = os.path.join(work, 'nep_' + key)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    shutil.copy(REAL[key][0], os.path.join(d, 'nep.txt'))
    open(os.path.join(d, 'nep.in'), 'w').write(NEP_IN)
    lines = open(REAL['xyz'][0]).read().split('\n')
    n = int(lines[0])
    lat = lines[1].split('Lattice="')[1].split('"')[0]
    with open(os.path.join(d, 'train.xyz'), 'w') as f:
        f.write('%d\nLattice="%s" energy=0 virial="0 0 0 0 0 0 0 0 0" '
                'Properties=species:S:1:pos:R:3:forces:R:3:bec:R:9 pbc="T T T"\n' % (n, lat))
        for l in lines[2:2 + n]:
            t = l.split()
            f.write('%s %s %s %s 0 0 0 %s\n' % (t[0], t[1], t[2], t[3], ' '.join(['0'] * 9)))
    r = subprocess.run([NEP_EXE], cwd=d, capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]
    return np.loadtxt(os.path.join(d, 'bec_train.out'))[:, :9]


def _ac3_check(z, ref):
    """|Z - ref|_i <= 1e-5 max|ref| + 5e-6 |ref_i| (the second term: %g prints 6 significant digits)."""
    bound = 1e-5 * np.max(np.abs(ref)) + 5e-6 * np.abs(ref)
    return bool(np.all(np.abs(z - ref) <= bound)), float(np.max(np.abs(z - ref)) / np.max(np.abs(ref)))


@pytest.mark.slow
@real
@pytest.mark.parametrize('models', [['c1'], ['c2'], ['c1', 'c2']])
def test_ac3_zbar_equals_nep_prediction(tmp_path, models):
    d, out = _run_real(str(tmp_path), 'g', 'm2c', models)
    z = _read_xyz_frames(os.path.join(d, 'd.xyz'))[0]['bec']
    ref = np.mean([_nep_bec(str(tmp_path), m) for m in models], axis=0)
    ok, rel = _ac3_check(z, ref)
    print('AC-3 %s: max|dZ|/max|Z| = %.3g (max|Z| = %.3g)' % (models, rel, np.max(np.abs(ref))))
    assert ok


@pytest.mark.slow
@real
def test_ac4_field_force_and_field_free_identity(tmp_path):
    w = str(tmp_path)
    E = [0.01, -0.02, 0.015]
    dE, _ = _run_real(w, 'E', 'm2c', ['c1', 'c2'], efield=E)
    d0, _ = _run_real(w, 'E0', 'm2c', ['c1', 'c2'], efield=[0, 0, 0])
    fe = _read_xyz_frames(os.path.join(dE, 'd.xyz'))[0]
    f0 = _read_xyz_frames(os.path.join(d0, 'd.xyz'))[0]
    expected = np.einsum('kba,b->ka', fe['bec'].reshape(-1, 3, 3), np.array(E))
    got = fe['forces'] - f0['forces']
    rel = np.max(np.abs(got - expected)) / np.max(np.abs(expected))
    print('AC-4 force: max|dF - Zbar E|/max|Zbar E| = %.3g' % rel)
    assert rel <= 1e-5
    # no field: bec_model leaves the dynamics of M2c untouched (byte identical)
    da, _ = _run_real(w, 'plain', 'm2c', [], steps=20, dt=0.5)
    db, _ = _run_real(w, 'withbec', 'm2c', ['c1', 'c2'], steps=20, dt=0.5, quantities='velocity')
    same = {n: open(os.path.join(da, n), 'rb').read() == open(os.path.join(db, n), 'rb').read()
            for n in ('thermo.out',)}
    fa, fb = _read_xyz_frames(os.path.join(da, 'd.xyz')), _read_xyz_frames(os.path.join(db, 'd.xyz'))
    same['forces+velocities'] = all(np.array_equal(a[k], b[k]) for a, b in zip(fa, fb) for k in ('forces', 'vel'))
    print('AC-4 field-free: byte identical to M2c alone: %s' % same)
    assert all(same.values())


@pytest.mark.slow
@real
def test_ac5_dpdt_equals_zbar_dot_v(tmp_path):
    d, _ = _run_real(str(tmp_path), 'i', 'm2c', ['c1', 'c2'], efield=[0.01, -0.02, 0.015], steps=10, dt=0.5)
    frames = _read_xyz_frames(os.path.join(d, 'd.xyz'))
    p = _read_dpdt(os.path.join(d, 'dpdt.out'))
    assert len(frames) == len(p) == 10
    worst = 0.0
    for fr_, row in zip(frames, p):
        ref = np.einsum('kac,kc->a', fr_['bec'].reshape(-1, 3, 3), fr_['vel'])
        worst = max(worst, np.max(np.abs(ref - row[1:4])) / np.max(np.abs(ref)))
    print('AC-5: max over steps |dpdt - sum Zbar^T v| / max|dpdt| = %.3g' % worst)
    assert worst <= 1e-5 + 5e-6  # 1e-5 plus the %g print floor


def _energy_balance(work, tag, E, dt, ps, restart):
    """NVE + constant field from `restart`: returns max|dK+dU|, max|W|, max|R| with R = dK + dU - W.
    Units: KE, PE in eV (thermo.out columns 2, 3); E in V/A; dpdt.out in e A/fs, so E.dpdt is eV/fs and
    W(t) = trapezoid(E . dM/dt) dt in eV, which equals sum_k F_field,k . v_k dt for F = Zbar E."""
    d = os.path.join(work, tag)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    shutil.copy(restart, os.path.join(d, 'model.xyz'))
    for key in ['m2c', 'c1', 'c2']:
        shutil.copy(REAL[key][0], os.path.join(d, key + '.txt'))
    open(os.path.join(d, 'run.in'), 'w').write(
        'potential m2c.txt\nbec_model c1.txt c2.txt\ndftd3 pbe 15 12 zero\ntime_step %g\nensemble nve\n'
        'add_efield 0 0 %.10g %.10g %.10g bec\ncompute_dpdt 1\ndump_thermo 1\nrun %d\n'
        % ((dt,) + tuple(E) + (int(round(ps * 1000 / dt)),)))
    r = subprocess.run([EXE], cwd=d, capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]
    th, dp = np.loadtxt(os.path.join(d, 'thermo.out')), np.loadtxt(os.path.join(d, 'dpdt.out'))
    tot = th[:, 1] + th[:, 2]
    dku = tot - tot[0]
    f = dp[:, 1:4] @ np.array(E)
    w = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * dt)])
    return np.max(np.abs(dku)), np.max(np.abs(w)), np.max(np.abs(dku - w))


@pytest.mark.slow
@real
def test_ac6_energy_balance_reduced(tmp_path):
    """Reduced AC-6 (0.5 ps): R = dK + dU - W shrinks with dt and is not larger than the field-free
    energy fluctuation by more than 2x (a Zbar not consistent with the field force would add O(W))."""
    w = str(tmp_path)
    eq = os.path.join(w, 'eq')
    os.makedirs(eq)
    shutil.copy(REAL['xyz'][0], os.path.join(eq, 'model.xyz'))
    shutil.copy(REAL['m2c'][0], os.path.join(eq, 'm2c.txt'))
    open(os.path.join(eq, 'run.in'), 'w').write(
        'potential m2c.txt\ndftd3 pbe 15 12 zero\nvelocity 300 seed 301\ntime_step 0.5\n'
        'ensemble nvt_bdp 300 300 200\ndump_restart 4000\nrun 4000\n')
    assert subprocess.run([EXE], cwd=eq, capture_output=True, text=True).returncode == 0
    E = [0.01 * 0.8165, -0.01 * 0.4082, 0.01 * 0.4082]  # |E| = 0.01 V/A
    res = {}
    for dt in (0.5, 0.25):
        r0 = _energy_balance(w, 'z%g' % dt, [0.0, 0.0, 0.0], dt, 0.5, os.path.join(eq, 'restart.xyz'))
        r1 = _energy_balance(w, 'e%g' % dt, E, dt, 0.5, os.path.join(eq, 'restart.xyz'))
        res[dt] = (r0, r1)
        print('AC-6 dt %g: field-free max|dK+dU| %.3e; field: max|W| %.3e max|R| %.3e' % (dt, r0[0], r1[1], r1[2]))
        assert r1[2] <= 2.0 * r0[0] + 1e-4
        assert r1[2] <= 0.5 * r1[1]
    assert res[0.25][1][2] < res[0.5][1][2]


def test_bec_models_do_not_initialise_dftd3(tmp_path):
    """Stage (b): a bec_model model reads no D3 line (D3 of the BEC models would only fill scratch);
    the potential keeps its D3, and the BEC does not depend on the dftd3 line."""
    files = {'s1.txt': _model(1), 's2.txt': _model(2), 's3.txt': _model(3)}
    kw = dict(efield=None, steps=1, dt=0)
    d1, _, out = _run(EXE, str(tmp_path), 'd3', files, 's1.txt', ['s2.txt', 's3.txt'],
                      post='dftd3 pbe 15 12 zero', **kw)
    assert out.count('Add DFT-D3') == 1
    d0, _, _ = _run(EXE, str(tmp_path), 'nod3', files, 's1.txt', ['s2.txt', 's3.txt'], **kw)
    b1 = _read_xyz_frames(os.path.join(d1, 'd.xyz'))[0]['bec']
    b0 = _read_xyz_frames(os.path.join(d0, 'd.xyz'))[0]['bec']
    assert _rel(b0, b1) <= 1e-6


# ---------------------------------------------------------------------------------------------
# AC-10: Zbar of the averaged models is the gradient of Pbar (finite differences, closed loop)
# AC-11: invariances of Zbar
# ---------------------------------------------------------------------------------------------
import ct_field_tests as ft  # noqa: E402  (host float64 reference of P: independent of the GPU BEC kernels)

SEEDS = {1: _model(1), 2: _model(2), 3: _model(3)}
SETS = [([2, 3], 'M=2'), ([2], 'M=1')]  # bec_model seeds; the force model is seed 1


def _files():
    return {'s%d.txt' % k: v for k, v in SEEDS.items()}


def _gpu_zbar(work, tag, seeds, pos, types, lat, efield=None, quantities='bec'):
    """Zbar (N, 9; includes sqrt(eps_inf)) and the force of one static evaluation with potential s1."""
    d, _, _ = _run(EXE, work, tag, _files(), 's1.txt', ['s%d.txt' % k for k in seeds], efield=efield,
                   steps=1, dt=0, struct=(pos, types, lat), quantities='force ' + quantities)
    fr = _read_xyz_frames(os.path.join(d, 'd.xyz'))[0]
    return fr['bec'], fr['forces']


def _host_models(work, seeds):
    """float64 host reference of the DR-005 pair form: P_m = sqrt(eps_m) sum_a h_a V_a (h from the
    twin model without charge_transfer, same weights)."""
    return [ft.Model(EXE, os.path.join(work, 'ref%d' % s), s, RC, RC, 2, 2) for s in seeds]


def _pbar(models, pos, types, lat):
    return np.mean([m.sqrt_eps * m.P(pos, types, lat) for m in models], axis=0)


@pytest.mark.parametrize('structure', STRUCTURES)
@pytest.mark.parametrize('seeds, label', SETS)
def test_ac10_zbar_is_gradient_of_mean_polarization(tmp_path, structure, seeds, label):
    """(i) central finite differences (delta 0.02 A) of Pbar = (1/M) sum_m sqrt(eps_m) P_m against the
    dumped Zbar, index [3 beta + alpha] = dPbar_beta / dr_alpha. Tolerance as DR-005 A1 (test_qnep_charge_
    transfer_bec.py): max abs 1e-3 e, relative rms 1e-2; it is set by the float32 network output h
    of the reference (about 2e-4 e) and the FD truncation at delta 0.02 A, not by the average."""
    w = str(tmp_path)
    pos, types, lat = _structure(structure)
    zbar, _ = _gpu_zbar(w, 'z', seeds, pos, types, lat)
    models = _host_models(w, seeds)
    atoms = [0, len(pos) // 2, len(pos) - 1]
    delta = 0.02
    err, ref = [], []
    for k in atoms:
        z_fd = np.zeros(9)
        for a in range(3):
            col = []
            for sgn in (+1, -1):
                p2 = pos.copy()
                p2[k, a] += sgn * delta
                col.append(_pbar(models, p2, types, lat))
            col = (col[0] - col[1]) / (2 * delta)
            for b in range(3):
                z_fd[3 * b + a] = col[b]
        err.append(zbar[k] - z_fd)
        ref.append(z_fd)
    err, ref = np.array(err), np.array(ref)
    rms_ref = np.sqrt(np.mean(ref ** 2))
    print('AC-10 FD %s %s: max abs err %.2e, rms err %.2e, rms Z %.3f' % (
        structure, label, np.max(np.abs(err)), np.sqrt(np.mean(err ** 2)), rms_ref))
    assert rms_ref > 0.02  # not vacuous
    assert np.max(np.abs(err)) <= 1e-3
    assert np.sqrt(np.mean(err ** 2)) / rms_ref <= 1e-2


@pytest.mark.parametrize('structure', STRUCTURES)
@pytest.mark.parametrize('seeds, label', SETS)
def test_ac10_closed_loop_work_vanishes(tmp_path, structure, seeds, label):
    """(ii) closed path r_k(theta) = r_k + A (cos theta - 1) + B sin theta (amplitude 0.15 A, 24 points,
    periodic rectangle rule). Loop integral of the dumped Zbar: I_beta = oint sum_k Zbar_k[beta, :] . dr_k
    (so the work of F = Zbar E is E . I), and the work of the applied field force F(E) - F(0).
    Gate I/S <= 3e-3 (as test_qnep_charge_transfer_field.py: float32 BEC noise and quadrature of 24 points),
    S = oint abs(integrand). Not vacuous: the transposed contraction (Z^T, not a gradient) gives >= 5e-2."""
    w = str(tmp_path)
    pos, types, lat = _structure(structure)
    rng = np.random.default_rng(0)
    A = rng.normal(0, 0.15, pos.shape)
    B = rng.normal(0, 0.15, pos.shape)
    npts = 24
    E = np.array([0.3, -0.2, 0.5])
    I = np.zeros(3)
    S = np.zeros(3)
    It = np.zeros(3)
    St = np.zeros(3)
    IF = 0.0
    SF = 0.0
    for i in range(npts):
        th = 2 * np.pi * i / npts
        r = pos + A * (np.cos(th) - 1) + B * np.sin(th)
        dr = -A * np.sin(th) + B * np.cos(th)
        z, fE = _gpu_zbar(w, 'l', seeds, r, types, lat, efield=E)
        _, f0 = _gpu_zbar(w, 'l0', seeds, r, types, lat, efield=[0, 0, 0])
        zz = z.reshape(len(pos), 3, 3)
        w_ = 2 * np.pi / npts
        integrand = np.einsum('kba,ka->b', zz, dr)
        I += integrand * w_
        S += np.abs(integrand) * w_
        integrand_t = np.einsum('kab,ka->b', zz, dr)  # transposed: not a gradient field
        It += integrand_t * w_
        St += np.abs(integrand_t) * w_
        wf = np.sum((fE - f0) * dr)
        IF += wf * w_
        SF += abs(wf) * w_
    print('AC-10 loop %s %s: max I/S %.2e, applied-force work / scale %.2e, transposed %.2e' % (
        structure, label, np.max(np.abs(I) / S), abs(IF) / SF, np.max(np.abs(It) / St)))
    assert np.max(np.abs(I) / S) <= 3e-3
    assert abs(IF) / SF <= 3e-3
    assert np.max(np.abs(It) / St) >= 5e-2


def _perm_case(structure):
    pos, types, lat = _structure(structure)
    return pos, types, lat


@pytest.mark.parametrize('structure', STRUCTURES)
def test_ac11_invariances_of_mean_zbar(tmp_path, structure):
    """Zbar of two bec_model models (potential s1): sum_k Zbar_k = 0, rigid translation, atom shifts by lattice
    vectors, and atom-order permutation (potential and bec_model permuted together; force of the potential
    permuted too, which confirms the common atom order, DES-0008 section 5). Absolute tolerance 1e-5 e per
    component: float32 values of 0.1..1 e with atomicAdd order noise (cf. the 1e-5 of
    test_qnep_charge_transfer_field.py), 45 atoms, sum_k error about sqrt(N) 6e-8."""
    w = str(tmp_path)
    tol = 1e-5
    pos, types, lat = _structure(structure)
    box = lat[0, 0]
    seeds = [2, 3]
    z0, f0 = _gpu_zbar(w, 'base', seeds, pos, types, lat, efield=[0.3, -0.2, 0.5])
    zz0 = z0.reshape(-1, 3, 3)
    ssum = np.max(np.abs(zz0.sum(axis=0)))
    print('AC-11 %s: max abs sum_k Zbar %.2e (max abs Z %.2f)' % (structure, ssum, np.max(np.abs(z0))))
    assert np.max(np.abs(z0)) > 0.05
    assert ssum <= tol
    # rigid translation
    zt, ft_ = _gpu_zbar(w, 'trans', seeds, pos + np.array([1.3, -2.1, 0.7]), types, lat, efield=[0.3, -0.2, 0.5])
    d_trans = np.max(np.abs(zt - z0))
    # shift of some atoms by lattice vectors
    rng = np.random.default_rng(3)
    shift = rng.integers(-1, 2, size=pos.shape) * box
    zi, fi = _gpu_zbar(w, 'image', seeds, pos + shift, types, lat, efield=[0.3, -0.2, 0.5])
    d_image = np.max(np.abs(zi - z0))
    # permutation of the atom order (types and positions together)
    perm = np.random.default_rng(5).permutation(len(pos))
    zp, fp = _gpu_zbar(w, 'perm', seeds, pos[perm], types[perm], lat, efield=[0.3, -0.2, 0.5])
    d_perm = np.max(np.abs(zp - z0[perm]))
    f_perm = np.max(np.abs(fp - f0[perm]))
    print('AC-11 %s: translation %.2e, lattice shift %.2e, permutation Zbar %.2e, permutation force (field on) %.2e' % (
        structure, d_trans, d_image, d_perm, f_perm))
    assert d_trans <= tol
    assert d_image <= tol
    assert d_perm <= tol
    # force of s1 plus the Zbar field force: both in the permuted order (printed with 17 digits, float noise)
    assert f_perm <= 1e-4 * max(1.0, np.max(np.abs(f0)))
    del ft_, fi


# ---------------------------------------------------------------------------------------------
# Numerical review M1: box change that switches small-box <-> large-box kernels
# ---------------------------------------------------------------------------------------------
def _deform_run(exe, work, tag, files, bec_models, dt=0.5):
    d = os.path.join(work, tag)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for name, text in files.items():
        open(os.path.join(d, name), 'w').write(text)
    pos, types = mk.make_structure(45, 13.5, 777, nt=2)
    fd.write_xyz(os.path.join(d, 'model.xyz'), pos, types, np.eye(3) * 13.5, group=True)
    lines = ['potential s2.txt'] + (['bec_model ' + ' '.join(bec_models)] if bec_models else [])
    block = ['ensemble nve', 'add_efield 0 0 0.3 -0.2 0.5 bec', 'compute_dpdt 1',
             'dump_xyz 1 d.xyz precision double force bec', 'dump_thermo 1', 'deform -0.005 1 1 1', 'run 200']
    lines += ['kspace ewald', 'velocity 300 seed 7', 'time_step %g' % dt] + block + block  # actions end with each run
    open(os.path.join(d, 'run.in'), 'w').write('\n'.join(lines) + '\n')
    r = subprocess.run([exe], cwd=d, capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout + r.stderr)[-1000:]
    return d


@pytest.mark.parametrize('dt', [0.0, 0.5])
def test_m1_box_change_across_small_large_switch(tmp_path, dt):
    """Two consecutive runs with deform from L = 13.5 A to 11.5 A (thickness limit 2.5 (rc + 1) = 12.5 A:
    large-box kernels first, small-box kernels later, in both the potential and the bec_model instance).
    dt = 0: the atoms do not move (only the box is deformed), so both runs see the same geometry at every
    frame; the bec of every frame with `potential s2` + `bec_model s2` equals that of `potential s2` alone
    to 1e-6 relative to the maximum (byte identity is not required: atomicAdd order). dt = 0.5 (NVE with
    field): the two trajectories separate from the 1-ulp float noise of the first force evaluation
    (chaotic growth, about 6e-8 at frame 0 and 1.6e-6 at frame 400, with the positions diverging by 1.5e-8),
    so only the first 5 frames are compared (<= 1e-6) and the growth is printed. Byte identity of repeated runs
    is NOT required and not found: with this deform case even `potential s2` alone differs between two runs
    of the same input (also with the b64adf1f baseline binary: bec up to 1.5e-7, forces 1.8e-8 at dt = 0),
    so the rerun difference of the plain run is measured as the noise floor and printed."""
    w = str(tmp_path)
    files = {'s2.txt': _model(1)}
    d_plain = _deform_run(EXE, w, 'plain', files, [], dt)
    d_bm = _deform_run(EXE, w, 'bm', files, ['s2.txt'], dt)
    d_plain2 = _deform_run(EXE, w, 'plain2', files, [], dt)
    fp, fb = _read_xyz_frames(os.path.join(d_plain, 'd.xyz')), _read_xyz_frames(os.path.join(d_bm, 'd.xyz'))
    assert len(fp) == len(fb) == 400
    head = open(os.path.join(d_bm, 'd.xyz')).read().split('\n')
    lat = [l for l in head if 'Lattice' in l]
    assert float(lat[0].split('Lattice="')[1].split('"')[0].split()[0]) > 13.0  # large-box kernels at the start
    assert float(lat[-1].split('Lattice="')[1].split('"')[0].split()[0]) < 12.0  # small-box kernels at the end
    diffs = [_rel(a['bec'], b['bec']) for a, b in zip(fp, fb)]
    print('M1 dt=%g: max relative bec difference frames 0-4 %.2e, all frames %.2e (frame 399: %.2e)' % (
        dt, max(diffs[:5]), max(diffs), diffs[-1]))
    assert max(diffs[:5]) <= 1e-6
    if dt == 0.0:
        assert max(diffs) <= 1e-6
    fp2 = _read_xyz_frames(os.path.join(d_plain2, 'd.xyz'))
    noise = [_rel(a['bec'], b['bec']) for a, b in zip(fp, fp2)]
    print('M1 dt=%g: plain run vs the same plain input rerun: bec frames 0-4 %.2e, all frames %.2e' % (
        dt, max(noise[:5]), max(noise)))


def _order_case(work, tag, potential, lines_before, files):
    d = os.path.join(work, tag)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for name, text in files.items():
        open(os.path.join(d, name), 'w').write(text)
    pos, types, lat = _structure(STRUCTURES[0])
    fd.write_xyz(os.path.join(d, 'model.xyz'), pos, types, lat, group=True)
    open(os.path.join(d, 'run.in'), 'w').write(
        '\n'.join(['potential %s' % potential, 'kspace ewald'] + lines_before +
                  ['bec_model s2.txt', 'ensemble nve', 'time_step 0.5', 'run 1']) + '\n')
    r = subprocess.run([EXE], cwd=d, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


@pytest.mark.parametrize('potential', ['s1.txt', 'nep.txt'])
@pytest.mark.parametrize('action', ['add_efield 0 0 0.1 0 0 bec', 'compute_dpdt 1', 'dump_xyz 1 d.xyz bec',
                                    'add_efield 0 0 0.1 0 0'])
def test_bec_model_after_a_bec_action_is_refused_with_a_hint(tmp_path, potential, action):
    """The same message for a qNEP and a plain NEP potential (the latter failed earlier with the
    non-qNEP message). `add_efield` without mode is a BEC consumer only for a qNEP potential."""
    nep = open(str(FIXTURES_DIR / 'models' / 'nep_water.txt')).read().replace('nep 2 O H', 'nep 2 Na Cl', 1)
    files = {'s1.txt': _model(1), 's2.txt': _model(2), 'nep.txt': nep}
    rc, out = _order_case(str(tmp_path), 'o', potential, [action], files)
    if potential == 'nep.txt' and action == 'add_efield 0 0 0.1 0 0':
        assert rc == 0  # charge mode of a non-qNEP potential does not use the BEC
    else:
        assert rc != 0 and 'bec_model must appear before the actions that use the BEC' in out, out[-400:]


def test_refuse_after_minimize(tmp_path):
    """minimize evaluates forces through Force::compute, so a later bec_model is refused like one after a run."""
    d = _run(EXE, str(tmp_path), 'min', {'s2.txt': _model(1)}, 's2.txt', [], check=False, steps=1)[0]
    open(os.path.join(d, 'run.in'), 'w').write(
        'potential s2.txt\nkspace ewald\nminimize sd 1e-3 3\nbec_model s2.txt\nensemble nve\ntime_step 0.5\nrun 1\n')
    r = subprocess.run([EXE], cwd=d, capture_output=True, text=True)
    assert r.returncode != 0 and 'bec_model must appear before the first run' in r.stdout + r.stderr
