"""Independent constrained least squares and momentum balances, then both physical execution paths of the
kernel checked against the reference on identical snapshots.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_momentum_restore.reference import pbd_momentum_restore
from neuron_sim.pbd.shape.pbd_momentum_restore.reference import pbd_momentum_restore as reference

TOL = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_check(actual, expected, terms=None, dtype=None):
    assert actual.shape == np.shape(expected)
    scale = np.abs(expected) if terms is None else terms
    precision = dtype or actual.dtype
    bound = 16 * np.finfo(precision).eps * (1 + scale)
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound, initial=0)
    assert ratio <= 1


def _reference_snapshot(dtype, nenv=1):
    rng = np.random.default_rng(32)
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, -1, 0], [0, 0, 1], [-1, 1, 0], [1, 1, -1], [-1, -1, -1]])
    shape = (nenv, len(nodes))
    position = nodes + rng.uniform(-0.125, 0.125, (*shape, 3))
    return dict(position=position.astype(dtype), velocity=rng.uniform(-0.25, 0.25, position.shape).astype(dtype),
                mass=rng.uniform(0.5, 2, shape).astype(dtype), fixed=np.zeros(shape, bool), valid=np.ones(shape, bool),
                target_linear=rng.uniform(-1, 1, (nenv, 3)).astype(dtype),
                target_angular=rng.uniform(-1, 1, (nenv, 3)).astype(dtype))


def _compare(data):
    for array in data.values():
        array.flags.writeable = False
    result = pbd_momentum_restore(**data)
    for field in result:
        if field is not result.rank:
            assert field.dtype == data['mass'].dtype
            assert np.isfinite(field).all()
    for env in range(len(result.center)):
        valid = data['valid'][env]
        mass = np.where(valid, data['mass'][env], 0).astype(float)
        position = np.where(valid[:, None], data['position'][env], 0).astype(float)
        speed = np.where(valid[:, None], data['velocity'][env], 0).astype(float)
        fixed = data['fixed'][env]
        free = (mass[:, None] > 0) & ~(fixed[:, None] if fixed.ndim == 1 else fixed)
        free = np.broadcast_to(free, speed.shape)
        center = np.average(position, axis=0, weights=mass) if mass.sum() else np.zeros(3)
        _reference_check(result.center[env], center)
        jac = np.zeros((6, speed.size))
        for node, weight in enumerate(mass):
            dx, dy, dz = position[node] - center
            jac[:, 3 * node:3 * node + 3] = weight * np.array([
                [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -dz, dy], [dz, 0, -dx], [-dy, dx, 0]])
        target = np.concatenate([data[key][env] for key in ('target_linear', 'target_angular')]).astype(float)
        delta = target - jac @ speed.ravel()
        _reference_check(np.r_[result.linear_delta[env], result.angular_delta[env]], delta,
                         abs(target) + abs(jac) @ abs(speed.ravel()))
        root = np.sqrt(np.repeat(mass, 3)[free.ravel()])
        matrix = jac[:, free.ravel()] / root
        solution, _, rank, _ = np.linalg.lstsq(matrix, delta, rcond=None)
        assert result.rank[env] == rank
        response = matrix @ matrix.T
        _reference_check(result.response[env], response, abs(matrix) @ abs(matrix.T))
        np.testing.assert_array_equal(result.inertia[env], result.response[env, 3:, 3:])
        change = np.zeros_like(speed)
        change[free] = solution / root
        _reference_check(result.correction[env], change)
        _reference_check(result.velocity[env], speed + change, abs(speed) + abs(change))
        np.testing.assert_array_equal(result.correction[env][~free], 0)
        np.testing.assert_array_equal(result.velocity[env][~free], speed[~free])
        remaining = delta - matrix @ solution if rank < 6 else np.zeros(6)
        terms = abs(target) + abs(jac) @ abs((speed + change).ravel())
        _reference_check(np.r_[result.linear_residual[env], result.angular_residual[env]], remaining, terms)
        _reference_check(jac @ result.velocity[env].astype(float).ravel(), target - remaining, terms,
                         result.velocity.dtype)
    return result


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_asymmetric(dtype, nenv):
    data = _reference_snapshot(dtype, nenv)
    data['fixed'][::2, 0] = True
    data['valid'][1::3, -1] = False
    for key in ('position', 'mass', 'velocity'):
        data[key][~data['valid']] = np.nan
    np.testing.assert_array_equal(_compare(data).rank, 6)


def test_direction_locks(dtype):
    data = _reference_snapshot(dtype, 7)
    fixed = np.zeros_like(data['position'], bool)
    fixed[:, :, 2] = True
    fixed[1::2, :, 1] = True
    data['fixed'] = fixed
    np.testing.assert_array_equal(_compare(data).rank, [5, 3, 5, 3, 5, 3, 5])


def test_mixed_rank(dtype):
    data = _reference_snapshot(dtype, 7)
    data['fixed'][:] = np.arange(7) >= np.arange(7)[:, None]
    data['mass'][0] = 0
    np.testing.assert_array_equal(_compare(data).rank, [0, 3, 5, 6, 6, 6, 6])


def test_already_at_target(dtype):
    data = _reference_snapshot(dtype)
    data['mass'][:] = 1
    data['position'][:] = np.arange(21).reshape(7, 3) % 5
    data['velocity'][:] = [2, -1, 0]
    data['position'][0, -1] -= data['position'].sum(axis=1)[0]
    data['target_linear'][:] = [14, -7, 0]
    data['target_angular'][:] = 0
    result = _compare(data)
    np.testing.assert_array_equal(result.correction, 0)
    np.testing.assert_array_equal(result.velocity, data['velocity'])


@pytest.mark.parametrize('mode', ['massless', 'locked', 'invalid', 'empty'])
def test_no_response(dtype, mode):
    data = _reference_snapshot(dtype)
    if mode == 'empty':
        for key in ('position', 'velocity', 'mass', 'fixed', 'valid'):
            data[key] = data[key][:, :0]
    elif mode == 'massless':
        data['mass'][:] = 0
    elif mode == 'locked':
        data['fixed'][:] = True
    else:
        data['valid'][:] = False
    result = _compare(data)
    np.testing.assert_array_equal(result.response, 0)
    np.testing.assert_array_equal(result.linear_residual, result.linear_delta)
    np.testing.assert_array_equal(result.angular_residual, result.angular_delta)
    if mode != 'locked':
        np.testing.assert_array_equal(result.center, 0)


@pytest.mark.parametrize('coincident', [False, True])
def test_line(dtype, coincident):
    data = _reference_snapshot(dtype)
    data['position'][:] = [4, -2, 3]
    if not coincident:
        data['position'][0, :, 0] += np.arange(7)
    data['mass'][0, -1] = 0
    data['target_angular'][:] = [2, -1, 1]
    result = _compare(data)
    assert result.rank[0] == (3 if coincident else 5)
    assert result.angular_residual[0, 0] == 2
    np.testing.assert_array_equal(result.inertia[:, 0], 0)


def test_coupled_unreachable(dtype):
    data = _reference_snapshot(dtype)
    data['mass'][:] = [1, 1, 0, 0, 0, 0, 0]
    data['position'][0, :2] = [[-1, 0, 0], [1, 0, 0]]
    data['velocity'][:] = 0
    data['fixed'] = np.ones_like(data['position'], bool)
    data['fixed'][0, 1, 1] = False
    data['target_linear'][:] = [0, 2, 0]
    data['target_angular'][:] = 0
    result = _compare(data)
    _reference_check(result.velocity[0, 1], np.array([0, 1, 0]))
    _reference_check(result.linear_residual[0], np.array([0, 1, 0]))
    _reference_check(result.angular_residual[0], np.array([0, 0, -1]))


def test_external_impulse_and_missing_spin(dtype):
    data = _reference_snapshot(dtype)
    data['mass'][:] = [1, 1, 0, 0, 0, 0, 0]
    data['position'][0, :2] = [[9, 3, -4], [11, 3, -4]]
    data['velocity'][:] = 0
    data['target_linear'][:] = [2, 0, 0]
    data['target_angular'][:] = [0, 0, 4]
    result = _compare(data)
    _reference_check(result.velocity[0, :2], np.array([[1, -2, 0], [1, 2, 0]]))
    translation_only = np.array([[1, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(translation_only.sum(axis=0), data['target_linear'][0])
    torque = np.cross(data['position'][0, :2] - [10, 3, -4], translation_only).sum(axis=0)
    np.testing.assert_array_equal(data['target_angular'][0] - torque, [0, 0, 4])


@pytest.mark.parametrize('bad', [-1, np.inf, np.nan])
def test_bad_mass(dtype, bad):
    data = _reference_snapshot(dtype)
    data['mass'][0, 0] = bad
    with pytest.raises(ValueError, match='mass'):
        pbd_momentum_restore(**data)


def _kernel_snapshot(case, nenv):
    rng = np.random.default_rng(132)
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, -1, 0], [0, 0, 1], [-1, 1, 0], [1, 1, -1], [-1, -1, -1]])
    shape = (nenv, len(nodes))
    position = (nodes + rng.uniform(-.125, .125, (*shape, 3))).astype(np.float32)
    velocity = rng.uniform(-.25, .25, position.shape).astype(np.float32)
    mass = rng.uniform(.5, 2, shape).astype(np.float32)
    linear, angular = rng.uniform(-1, 1, (2, nenv, 3)).astype(np.float32)
    fixed, valid = np.zeros(shape, bool), np.ones(shape, bool)
    if case == 'line':
        position[:] = np.arange(-3, 4)[:, None] * [1, -1, 2] + [3, 2, -4]
        mass[:] = 1
    elif case == 'locks':
        fixed = np.zeros(position.shape, bool)
        fixed[:, :, 2] = True
        fixed[1::2, :, 1] = True
    elif case == 'mixed':
        fixed[:] = np.arange(7) >= np.arange(nenv)[:, None]
        mass[0] = 0
    elif case == 'tail':
        fixed[::2, 0] = True
        valid[1::3, -1] = False
        mass[:, 2] = 0
        velocity[:, 2, 0] = -0.
        position[~valid] = velocity[~valid] = mass[~valid] = np.nan
        angular[-1] = [2, -2, 1]
    elif case == 'frozen':
        fixed[:] = True
        valid[0] = False
    elif case == 'coupled':
        position[:] = [4, -2, 3]
        position[0, :2] = [[-1, 0, 0], [1, 0, 0]]
        mass[0] = [1, 1, 0, 0, 0, 0, 0]
        velocity[0] = 0
        fixed = np.zeros(position.shape, bool)
        fixed[0] = True
        fixed[0, 1, 1] = False
        linear[0] = [0, 2, 0]
        angular[0] = 0
    elif case == 'rotation':
        velocity.fill(0)
        linear.fill(0)
        angular[:] = [1, -2, 3]
    return position, velocity, mass, linear, angular, fixed, valid


def _compiled(inputs, tmp_path, monkeypatch):
    from neuron_sim.pbd.shape.pbd_momentum_restore import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    from tests.support.compiled import compile_trn2, instruction_counts

    nenv, particles = inputs[2].shape
    kernel = device.build(particles)
    assert kernel.reads == ('position', 'velocity', 'mass', 'target_linear', 'target_angular', 'fixed', 'valid')
    assert kernel.sbuf_peak <= 212984 and kernel.instructions['DMA'] == 17
    data = SimpleNamespace(nenv=nenv, **dict(zip(kernel.reads, inputs, strict=True)))
    if data.fixed.ndim == 2:
        data.fixed = np.broadcast_to(data.fixed[..., None], data.position.shape)
    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        size = Path(neff).stat().st_size
        counts = instruction_counts(folder)
        assert size and counts['TENSOR_REDUCE'] and counts['TENSOR_TENSOR']
        assert len(result) == 10 and result[5].dtype == np.int32
        chunks.append(result)
    assert len(chunks) == (nenv + 127) // 128
    shapes = ((3,), (3,), (3,), (6, 6), (3, 3), (), (particles, 3), (particles, 3), (3,), (3,))
    return device.MomentumRestore(*(np.concatenate(parts).reshape(-1, *shape)[:nenv]
                                    for parts, shape in zip(zip(*chunks, strict=True), shapes, strict=True)))


def _kernel_check(inputs, actual, expected):
    position, velocity, mass, linear, angular, fixed, valid = inputs
    weights = np.where(valid, mass, 0).astype(float)[..., None]
    locked = fixed[..., None] if fixed.ndim == 2 else fixed
    free = np.broadcast_to((weights > 0) & ~locked, velocity.shape)
    radius = np.where(weights > 0, position.astype(float) - expected.center[:, None], 0)
    axes = np.broadcast_to(np.eye(3), (*mass.shape, 3, 3))
    rows = np.concatenate((axes, np.cross(radius[..., None, :], axes)), axis=-1)
    design = abs(rows * (np.sqrt(weights) * free)[..., None]).reshape(len(mass), -1, 6)
    response = design.swapaxes(1, 2) @ design
    scales = dict(response=response, inertia=response[:, 3:, 3:],
                  velocity=abs(np.where(valid[..., None], velocity, 0)) + abs(expected.correction))
    for suffix, speed in (('delta', velocity), ('residual', expected.velocity)):
        momentum = weights * abs(np.where(weights > 0, speed, 0))
        scales['linear_' + suffix] = abs(linear) + momentum.sum(axis=1)
        scales['angular_' + suffix] = abs(angular) + (abs(rows[..., 3:]) * momentum[..., None]).sum(axis=(1, 2))
    np.testing.assert_array_equal(actual.rank, expected.rank)
    np.testing.assert_array_equal(actual.inertia, actual.response[:, 3:, 3:])
    np.testing.assert_array_equal(actual.velocity[~free].view('u4'), expected.velocity[~free].view('u4'))
    np.testing.assert_array_equal(actual.correction[~free].view('u4'), 0)
    for name in expected._fields:
        if name == 'rank':
            continue
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        assert np.isfinite(got).all()
        error = abs(got.astype(float) - want)
        bound = TOL * (1 + scales.get(name, abs(want.astype(float))))
        ratio = error / bound
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, got[worst], want[worst])


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'nenv'), [('cluster', 1), ('line', 7), ('locks', 7), ('mixed', 7),
                                           ('frozen', 7), ('tail', 129), ('coupled', 7), ('rotation', 1)])
def test_restore(backend, case, nenv, tmp_path, monkeypatch):
    from neuron_sim.pbd.shape.pbd_momentum_restore import kernel as device

    inputs = _kernel_snapshot(case, nenv)
    expected = reference(*inputs)

    def run(folder):
        if backend == 'compiled':
            return _compiled(inputs, folder, monkeypatch)
        return device.pbd_momentum_restore(*inputs)

    actual = run(tmp_path)
    _kernel_check(inputs, actual, expected)
    if case in ('cluster', 'tail', 'rotation'):
        np.testing.assert_array_equal(actual.rank, 6)
    elif case == 'line':
        np.testing.assert_array_equal(actual.rank, 5)
        assert np.linalg.norm(actual.angular_residual) > 0
    elif case == 'mixed':
        np.testing.assert_array_equal(actual.rank, [0, 3, 5, 6, 6, 6, 6])
    elif case == 'locks':
        np.testing.assert_array_equal(actual.rank, [5, 3, 5, 3, 5, 3, 5])
    elif case == 'frozen':
        np.testing.assert_array_equal(actual.rank, 0)
        np.testing.assert_array_equal(actual.angular_delta, actual.angular_residual)
    elif case == 'coupled':
        np.testing.assert_array_equal(actual.rank, [1, 3, 3, 3, 3, 3, 3])
        np.testing.assert_allclose(actual.velocity[0, 1], [0, 1, 0], atol=TOL, rtol=TOL)
        np.testing.assert_allclose(actual.angular_residual[0], [0, 0, -1], atol=TOL, rtol=TOL)
    if case == 'rotation':
        original = device._solve

        def omit_angular(cx, rows, mass, delta):
            translation = cx.binary('copy', delta)
            cx.issue('fill', translation.cols(3, 3), delta.cols(3, 3), 0.)
            result = original(cx, rows, mass, translation)
            cx.release(translation)
            return result

        (tmp_path / 'mutant').mkdir()
        monkeypatch.setattr(device, '_solve', omit_angular)
        broken = run(tmp_path / 'mutant')
        np.testing.assert_array_equal(broken.correction, 0)
        np.testing.assert_array_equal(broken.angular_residual, inputs[4])
        with pytest.raises(AssertionError, match='correction'):
            _kernel_check(inputs, broken, expected)
