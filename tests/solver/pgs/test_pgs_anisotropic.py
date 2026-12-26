"""Independent contact-space replay and closed-form material-axis checks, then every material-frame contact commit of the kernel on both backends."""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_anisotropic.reference import pgs_anisotropic
from neuron_sim.solver.pgs.pgs_rigid_step.reference import ContactHistory
from tests.support import compiled
from tests.support.chip_probe import resources


def _project(pair, radii):
    result = np.zeros(2)
    axes = np.flatnonzero(radii > 0)
    if len(axes) == 1:
        axis = axes[0]
        result[axis] = np.clip(pair[axis], -radii[axis], radii[axis])
    elif len(axes) == 2:
        squared = sum((value / radius) ** 2 for value, radius in zip(pair, radii, strict=True))
        result = pair * min(1., squared ** -.5) if squared else pair
    return result


def _replay(cvel, inv_mass, inv_inertia, body_id, arm, normal, material, contact_id, valid, friction,
            iterations, history):
    count = len(valid)
    basis = np.zeros((count, 3, 3))
    probes = np.eye(cvel.size).reshape(cvel.size, *cvel.shape)
    jac = np.zeros((count, 3, cvel.size))
    inverse = np.zeros((cvel.size, cvel.size))
    for body, mass in enumerate(inv_mass):
        start = 6 * body
        inverse[start:start + 3, start:start + 3] = inv_inertia[body]
        inverse[start + 3:start + 6, start + 3:start + 6] = mass * np.eye(3)
    for slot in np.flatnonzero(valid):
        unit = normal[slot] / np.linalg.norm(normal[slot])
        first = material[slot] - unit * (unit @ material[slot])
        first /= np.linalg.norm(first)
        basis[slot] = unit, first, np.cross(unit, first)
        for side, body in enumerate(body_id[slot]):
            point = probes[:, body, 3:] + np.cross(probes[:, body, :3], arm[slot, side])
            jac[slot] += (2 * side - 1) * basis[slot] @ point.T
    rows = jac.reshape(3 * count, cvel.size)
    change = inverse @ rows.T
    matrix = rows @ change
    free = rows @ cvel.ravel()
    live = valid & (matrix.diagonal().reshape(count, 3) > 0).all(axis=1)
    basis[~live] = 0
    source = np.full(count, -1, dtype=np.intp)
    point = np.zeros((count, 3))
    available = {}
    for old in np.flatnonzero(history.valid):
        available.setdefault(history.contact_id[old], old)
    for slot in np.flatnonzero(live):
        old = available.pop(contact_id[slot], -1)
        source[slot] = old
        if old >= 0:
            local = (basis[slot] @ history.frame[old].T) @ history.impulse[old]
            point[slot, 0] = max(0., local[0])
            point[slot, 1:] = _project(local[1:], point[slot, 0] * friction[slot])

    def trial(row):
        other = sum(value * point.flat[col] for col, value in enumerate(matrix[row]) if col != row)
        return -(free[row] + other) / matrix[row, row]

    forces, speeds = [], []
    for step in range(iterations + 1):
        if step:
            for slot in np.flatnonzero(live):
                row = 3 * slot
                point[slot, 0] = max(0., trial(row))
                pair = np.array([trial(row + 1), trial(row + 2)])
                point[slot, 1:] = _project(pair, friction[slot] * point[slot, 0])
        forces.append(point.copy())
        speeds.append(cvel + (change @ point.ravel()).reshape(cvel.shape))
    return source, live, basis, np.array(forces), np.array(speeds)


def _scene(dtype, nenv):
    rng = np.random.default_rng(4617)

    def batch(values, kind=dtype):
        return np.repeat(np.array(values, dtype=kind)[None], nenv, axis=0)

    cvel = rng.uniform(-.4, .4, (nenv, 4, 6)).astype(dtype)
    cvel[:, 1, 3] -= 1
    cvel[:, 2, 4] -= 1
    mass = batch([0, .75, 1, 0])
    inertia = mass[..., None, None] * np.array([[1, .25, 0], [.25, .75, -.125], [0, -.125, .5]], dtype)
    body = batch([[0, 1], [1, 2], [2, 3], [3, 0]], int)
    arm = rng.uniform(-.5, .5, (nenv, 4, 2, 3)).astype(dtype)
    normal = batch([[2, 0, 0], [0, 3, 0], [0, -3, 4], [1, 0, 0]])
    material = batch([[1, 3, 4], [4, 1, -3], [1, 0, 0], [0, 1, 0]])
    material[:, 0, 1:] += rng.uniform(-1, 1, (nenv, 2)).astype(dtype)
    ids = batch([61, 22, 13, 10], int)
    valid = batch([True] * 4, bool)
    valid[1::3, 2] = False
    body[~valid] = -999
    arm[~valid] = material[~valid] = normal[~valid] = np.nan
    friction = batch([[.25, .8], [.6, .2], [0, .4], [1, 1]])
    friction[~valid] = np.nan
    history = ContactHistory(batch([22, 61, 61, 10, 99], int), batch([True] * 5, bool),
                             batch([np.eye(3)] * 5), batch([[.1, .4, -.3], [.5, -.3, .4],
                                                           [1, 0, 0], [2, 0, 0], [0, 0, 0]]))
    return (cvel, mass, inertia, body, arm, normal, material, ids, valid, friction), history


def _reference_check(actual, expected, dtype):
    assert actual.dtype == dtype
    assert actual.shape == expected.shape
    error = np.abs(actual.astype(float) - expected)
    bound = 16 * np.finfo(dtype).eps * (np.abs(expected) + 1)
    assert np.all(error <= bound), (error / bound).max()
    return error.max(initial=0), (error / bound).max(initial=0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 2, 5])
def test_shared_rounds(dtype, nenv, iterations):
    args, history = _scene(dtype, nenv)
    result = pgs_anisotropic(*args, iterations, history)

    def double(array):
        return array.astype(float) if array.dtype.kind == 'f' else array

    expected = []
    for env in range(nenv):
        old = ContactHistory(*(double(value[env]) for value in history))
        expected.append(_replay(*(double(value[env]) for value in args), iterations, old))
    source, live, frame, forces, speeds = map(np.stack, zip(*expected, strict=True))
    np.testing.assert_array_equal(result.source, source)
    np.testing.assert_array_equal(result.history.valid, live)
    np.testing.assert_array_equal(result.history.contact_id, np.where(live, args[7], 0))
    np.testing.assert_array_equal(result.history.impulse, result.impulse)
    np.testing.assert_array_equal(result.impulse[~live], 0)
    np.testing.assert_array_equal(result.history.frame[~live], 0)
    np.testing.assert_array_equal(result.cvel[:, [0, 3]], args[0][:, [0, 3]])
    np.testing.assert_array_equal(result.round_cvel[:, :, [0, 3]], speeds[:, 1:, [0, 3]])
    for got, want in ((result.history.frame, frame), (result.round_impulse, forces[:, 1:]),
                      (result.round_cvel, speeds[:, 1:]), (result.impulse, forces[:, -1]), (result.cvel, speeds[:, -1])):
        _reference_check(got, want, dtype)


def _single(dtype, velocity, friction, material=(0, 1, 0), iterations=1, history=None, valid=True):
    cvel = np.zeros((1, 2, 6), dtype)
    cvel[0, 1, 3:] = velocity
    return pgs_anisotropic(cvel, np.array([[0, 1]], dtype), np.zeros((1, 2, 3, 3), dtype),
                           np.array([[[0, 1]]]), np.zeros((1, 1, 2, 3), dtype), np.array([[[1, 0, 0]]], dtype),
                           np.array([[material]], dtype), np.array([[42]]), np.array([[valid]]),
                           np.array([[friction]], dtype), iterations, history)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('friction, expected', [
    ((.5, 1), (2, .6, 1.6)), ((1, 1), (2, 6 / 5, 8 / 5)), ((0, 1), (2, 0, 2)),
    ((.5, 0), (2, 1, 0)), ((0, 0), (2, 0, 0)), ((3, 4), (2, 3, 4)),
])
def test_ellipse(dtype, friction, expected):
    velocity = (-2, -3, -8 if friction == (.5, 1) else -4)
    result = _single(dtype, velocity, friction)
    _reference_check(result.impulse[0, 0], np.array(expected), dtype)
    _reference_check(result.cvel[0, 1, 3:], np.add(velocity, expected), dtype)
    np.testing.assert_array_equal(result.impulse[0, 0, 1:][np.equal(friction, 0)], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('direction', [(0, 0, 0), (-4, 0, 0), (2, 1e-16, 0)])
def test_degenerate_direction(dtype, direction):
    result = _single(dtype, (-1, 2, 0), (.25, 1), direction)
    np.testing.assert_array_equal(result.history.frame[0, 0], np.eye(3))
    np.testing.assert_array_equal(result.impulse[0, 0], [1, -.25, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rotate_retire_and_reappear(dtype):
    first = _single(dtype, (-2, -1, -2), (2, 2))
    rotated = _single(dtype, (0, 0, 0), (.5, 0), (3, 0, 1), 0, first.history)
    np.testing.assert_array_equal(rotated.source, [[0]])
    np.testing.assert_array_equal(rotated.impulse[0, 0], [2, 1, 0])
    np.testing.assert_array_equal(rotated.cvel[0, 1, 3:], [2, 0, 1])
    removed = _single(dtype, (0, 0, 0), (2, 2), history=rotated.history, valid=False)
    assert not removed.history.valid.any()
    again = _single(dtype, (0, 0, 0), (2, 2), iterations=0, history=removed.history)
    np.testing.assert_array_equal(again.source, -1)
    np.testing.assert_array_equal(again.cvel, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_release_warm_impulse(dtype):
    first = _single(dtype, (-2, -1, -2), (2, 2))
    result = _single(dtype, (1, -3, 4), (2, 2), history=first.history)
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.cvel[0, 1, 3:], [1, -3, 4])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_project_before_shared_contact(dtype):
    cvel = np.zeros((1, 3, 6), dtype)
    cvel[0, 1, 3:] = [-2, -4, 0]
    result = pgs_anisotropic(cvel, np.array([[0, 1, 0]], dtype), np.zeros((1, 3, 3, 3), dtype),
                             np.array([[[0, 1], [1, 2]]]), np.zeros((1, 2, 2, 3), dtype),
                             np.array([[[1, 0, 0], [0, -1, 0]]], dtype),
                             np.array([[[0, 1, 0], [0, 0, 1]]], dtype), np.array([[1, 2]]),
                             np.ones((1, 2), bool), np.array([[[.5, 2], [0, 0]]], dtype), 2)
    np.testing.assert_array_equal(result.round_impulse[0, 0], [[2, 1, 0], [3, 0, 0]])
    np.testing.assert_array_equal(result.round_impulse[0, 1], result.round_impulse[0, 0])
    np.testing.assert_array_equal(result.round_cvel, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty_slots(dtype):
    args, history = _scene(dtype, 7)
    empty = pgs_anisotropic(*args[:3], *(value[:, :0] for value in args[3:]), 2, history)
    assert empty.round_impulse.shape == (7, 2, 0, 3)
    np.testing.assert_array_equal(empty.cvel, args[0])
    cold = pgs_anisotropic(*args, 0, empty.history)
    np.testing.assert_array_equal(cold.source, -1)
    np.testing.assert_array_equal(cold.cvel, args[0])
    with pytest.raises(ValueError, match='nonnegative'):
        pgs_anisotropic(*args, -1)


def _inputs(args, history):
    from neuron_sim.solver.pgs.pgs_anisotropic import kernel as device

    fields = dict(zip(device.BINDING.reads, (*args, *history), strict=True))
    return SimpleNamespace(nenv=len(args[0]), **fields)


def _check(args, history, iterations, batches):
    from neuron_sim.solver.pgs.pgs_anisotropic import kernel as device

    expected = pgs_anisotropic(*args, iterations, history)
    seed = pgs_anisotropic(*args, 0, history)
    impulse = np.concatenate((seed.impulse[:, None], expected.round_impulse), axis=1)
    velocity = np.concatenate((seed.cvel[:, None], expected.round_cvel), axis=1)
    previous = np.zeros_like(impulse)
    previous[:, 1:] = impulse[:, :-1]
    targets = (expected.source, expected.history.contact_id, expected.history.valid, expected.history.frame,
               impulse, impulse - previous, velocity)
    nenv, count = expected.source.shape
    assert len(batches) == (nenv + 127) // 128
    results = []
    for name, parts, target in zip(device.BINDING.writes, zip(*batches, strict=True), targets, strict=True):
        dtype = np.float32 if target.dtype == np.float32 else np.int32
        for part in parts:
            assert part.dtype == dtype and part.shape[:2] == (128, 1)
        actual = np.concatenate(parts)[:nenv].reshape(target.shape)
        results.append(actual)
        if dtype == np.int32:
            np.testing.assert_array_equal(actual, target)
            continue
        error = np.abs(actual.astype(float) - target)
        scale = np.abs(target.astype(float)) + 1
        if name == 'delta':
            steps = np.maximum(1, np.arange(iterations + 1))[None, :, None, None]
            scale = (np.abs(impulse.astype(float)) + np.abs(previous.astype(float)) + 1) * steps
        relative = error / (16 * np.finfo(np.float32).eps * scale)
        index = np.unravel_index(relative.argmax(), relative.shape)
        assert relative.max() <= 1, (name, index, actual[index], target[index], relative.max())
    _, ids, live, frame, forces, changes, speeds = results
    inactive = ~expected.history.valid
    np.testing.assert_array_equal(frame[inactive], 0.)
    for values in (forces, changes):
        np.testing.assert_array_equal(values.swapaxes(1, 2)[inactive], 0.)
    fixed = (args[1] == 0) & ~args[2].any(axis=(-2, -1))
    np.testing.assert_array_equal(speeds.swapaxes(1, 2)[fixed].view(np.uint32),
                                  velocity.swapaxes(1, 2)[fixed].view(np.uint32))
    assert ids.shape == (nenv, count)
    return ContactHistory(ids, live.astype(bool), frame, forces[:, -1])


def _compiler(program, folder, rounds):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    args, history = _scene(np.float32, 7)
    initial, = program.batches(_inputs(args, history))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](program.function, *initial, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA']
    _check(args, history, rounds, [first])
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(*ports):
        for name, port in zip(program.reads, ports, strict=True):
            np.save(work / f'{name}.npy', port)
        for output in outputs:
            output.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True, capture_output=True)
        return tuple(np.load(output) for output in outputs)

    return replay


@pytest.fixture(scope='module', params=['nki', 'compiler'])
def backend(request):
    return request.param


@pytest.fixture(scope='module', params=[0, 1, 2, 5])
def scan(request, backend, tmp_path_factory):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.pgs.pgs_anisotropic import kernel as device

    rounds = request.param
    program = device.build(nbody=4, ncon=4, nhistory=5, iterations=rounds)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    if backend == 'compiler':
        launch = _compiler(program, tmp_path_factory.mktemp(f'pgs{rounds}'), rounds)
    else:
        def launch(*ports):
            with _testing.simulator_only():
                return program.simulate_batch(*ports)

    def run(args, history):
        outputs = [launch(*ports) for ports in program.batches(_inputs(args, history))]
        return _check(args, history, rounds, outputs)

    return run


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_rotating_shared(scan, nenv):
    args, history = _scene(np.float32, nenv)
    first = scan(args, history)
    args[6][:, 0] = [0, -4, 3]
    args[6][:, 1] = [0, 2, 0]
    args[9][:, 1] = [.35, 0]
    args[0][-1, 1, 3] -= .25
    args[7][:, [0, 1]] = args[7][:, [1, 0]]
    warm = ContactHistory(*(np.concatenate((field, np.zeros_like(field[:, :1])), axis=1) for field in first))
    second = scan(args, warm)
    assert np.any(first.frame[:, 0] != second.frame[:, 0])
    assert np.any(first.impulse != second.impulse)
    np.testing.assert_array_equal(second.impulse[:, 1, 2], 0.)


@pytest.mark.simulator
@pytest.mark.compiled
def test_retire_and_rebind(scan):
    args, history = _scene(np.float32, 7)
    args[0][:, 0, 1] = -0.
    args[8][0] = False
    args[5][1, 0] = 0
    args[6][2, 0] = 0
    args[7][3, 1] = args[7][3, 0]
    args[9][4, 0] = 0
    args[3][5, 0] = [2, 1]
    args[7][6, :2] = [16777216, 16777217]
    history.contact_id[6, :2] = [16777217, 16777216]
    history.valid[4] = False
    history.impulse[4] = np.nan
    result = scan(args, history)
    assert not result.valid[0].any() and not result.valid[1, 0]
    np.testing.assert_array_equal(result.impulse[4, 0, 1:], 0.)
