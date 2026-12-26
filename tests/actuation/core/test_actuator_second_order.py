"""Exercise the same runtime drive inputs through NKI and trn2 instruction simulation, and independent
state-space and equilibrium checks for second-order drives.
"""

from pathlib import Path

import numpy as np
import pytest
expm = pytest.importorskip("scipy.linalg").expm

from neuron_sim.actuation.core.actuator_second_order import reference as numpy_ref  # noqa: E402
from neuron_sim.actuation.core.actuator_second_order import reference as actuator_second_order  # noqa: E402


def _run(level, kernel, inputs, folder):
    from neuron_sim.actuation.core.actuator_second_order import kernel as drive

    data = drive.bind(**inputs)
    if level == 'nki':
        result = kernel.simulate(data)
        return tuple(getattr(result, name) for name in kernel.writes)

    from tests.support import compiled

    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(
            kernel.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for tile, name in zip(outputs, kernel.writes, strict=True):
            assert tile.dtype == np.float32
            assert tile.shape[:2] == (128, kernel.G)
            assert tile.size == 128 * kernel.G * getattr(data, name).shape[1]
        chunks.append(outputs)
    return tuple(np.concatenate(parts).reshape(-1, getattr(data, name).shape[1])[:data.nenv]
                 for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True))


def _check(actual, expected, inputs, previous):
    from neuron_sim.actuation.core.actuator_second_order import kernel as drive

    enabled = inputs['enabled']
    contributions = np.where(enabled[..., None], inputs['actuator_moment'], 0).astype(float)
    scale = np.abs(contributions * expected.actuator_force[..., None]).sum(axis=1)
    for name, got, ref in zip(drive.BINDING.writes, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        error = abs(got.astype(float) - ref)
        magnitude = scale if name == 'qfrc_actuator' else abs(ref.astype(float))
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + magnitude))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert np.all(ratio <= 1), (name, worst, got[worst], ref[worst], ratio.max())
    same_start = numpy_ref.run(*previous, **inputs)
    for got, ref in zip(actual[:3], same_start[:3], strict=True):
        np.testing.assert_array_equal(got[~enabled].view(np.uint32), ref[~enabled].view(np.uint32))
    lower, upper = inputs['actrange'].T
    endpoint = (expected.act == lower) | (expected.act == upper)
    np.testing.assert_array_equal(actual[0][endpoint], expected.act[endpoint])
    stopped = endpoint & (expected.act_dot == 0)
    np.testing.assert_array_equal(actual[1][stopped], 0)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv,frames', [
    ('under', 1, 1), ('critical', 7, 1), ('over', 7, 1), ('near', 7, 1),
    ('limits', 1, 2), ('zero', 7, 1), ('rebind', 129, 3),
])
def test_step(level, case, nenv, frames, tmp_path, monkeypatch):
    from neuron_sim.actuation.core.actuator_second_order import kernel as drive

    rng = np.random.default_rng(192 + nenv)
    shape = (nenv, 4)
    kernel = drive.build(nu=4, nv=3)
    previous = (rng.uniform(-0.25, 0.25, shape).astype('f'), rng.uniform(-1, 1, shape).astype('f'))
    reference = tuple(value.copy() for value in previous)
    ratios = {
        'under': [0, 0.2, 0.5, 0.9], 'critical': [1] * 4, 'over': [1.1, 1.5, 2, 5],
        'near': [np.nextafter(np.float32(1), np.float32(0)), 1, np.nextafter(np.float32(1), np.float32(2)), 1.01],
    }
    for frame in range(frames):
        limits = np.tile(np.array([-0.75, 0.75], 'f'), (4, 1))
        damping = np.roll(np.array(ratios.get(case, [0.3, 1, 1.5, 0]), 'f'), frame)
        ctrl = rng.uniform(-1, 1, shape).astype('f')
        enabled = np.ones(shape, bool)
        reset = np.zeros(nenv, bool)
        moment = rng.uniform(-2, 2, (nenv, 4, 3)).astype('f')
        if case == 'limits':
            ctrl[:] = [40, -40, 20, -20] if frame == 0 else [-1, 1, -1, 1]
        if case == 'zero':
            previous = reference = (np.array([[0.75, -0.75, 0.75, -0.75]] * nenv, 'f'),
                                    np.array([[1, -1, -1, 1]] * nenv, 'f'))
        if case == 'rebind':
            enabled = (np.arange(nenv * 4).reshape(shape) + frame) % 5 != 0
            reset = (np.arange(nenv) + frame) % 13 == 12
            limits[2:] = [[0.125, 0.75], [-0.25, -0.25]]
            ctrl[~enabled] = np.nan
            moment[~enabled] = np.nan
        inputs = dict(ctrl=ctrl, timestep=0. if case == 'zero' else 0.125, omega=np.array([2, 3, 4, 5], 'f'),
                      damping=damping, actrange=limits, gain=np.array([2, -1, 0.75, 1], 'f'),
                      bias=np.array([0.125, 0.5, -0.25, 0], 'f'), actuator_moment=moment, enabled=enabled, reset=reset)
        expected = numpy_ref.run(*reference, **inputs)
        actual = _run(level, kernel, dict(inputs, act=previous[0], act_dot=previous[1]), tmp_path / str(frame))
        _check(actual, expected, inputs, previous)
        if case == 'limits':
            if frame == 0:
                np.testing.assert_array_equal(actual[0], [[0.75, -0.75, 0.75, -0.75]])
                np.testing.assert_array_equal(actual[1], 0)
            else:
                assert np.all(abs(actual[0]) < 0.75) and np.all(previous[0] * actual[1] < 0)
        previous, reference = actual[:2], expected[:2]


def _inputs(dtype, nenv=1):
    return dict(
        act=np.zeros((nenv, 4), dtype), act_dot=np.zeros((nenv, 4), dtype),
        ctrl=np.ones((nenv, 4), dtype), timestep=0.125,
        omega=np.array([2, 3, 4, 1], dtype), damping=np.array([0.35, 1, 2, 0], dtype),
        actrange=np.array([[-1, 1], [-0.5, 0.75], [-1, 2], [-2, 2]], dtype),
        gain=np.array([2, -1, 0.75, 1], dtype), bias=np.array([0.125, 0.5, -0.25, 0], dtype),
        actuator_moment=np.tile(np.array([[1, -2, 0], [-1, 1, 2], [0, 1, -1], [2, 0, 1]], dtype), (nenv, 1, 1)),
    )


def _reference(data, state):
    position, velocity = state.copy()
    active = data['enabled']
    for drive, (freq, ratio) in enumerate(zip(data['omega'].astype(float), data['damping'].astype(float), strict=True)):
        matrix = np.array([[0, 1], [-freq**2, -2 * ratio * freq]])
        transition = expm(data['timestep'] * matrix)
        low, high = data['actrange'][drive].astype(float)
        position[data['reset'], drive] = np.clip(0, low, high)
        velocity[data['reset'], drive] = 0
        rows = active[:, drive]
        target = data['ctrl'][rows, drive].astype(float)
        initial = np.stack([position[rows, drive] - target, velocity[rows, drive]])
        offset, speed = transition @ initial
        position[rows, drive] = np.clip(target + offset, low, high)
        at_low = position[rows, drive] == low
        at_high = position[rows, drive] == high
        speed[at_low] = np.maximum(speed[at_low], 0)
        speed[at_high] = np.minimum(speed[at_high], 0)
        velocity[rows, drive] = speed
    force = np.where(active, position * data['gain'] + data['bias'], 0)
    terms = force[:, :, None] * data['actuator_moment']
    return (position, velocity, force, terms.sum(axis=1)), abs(terms).sum(axis=1)


def _reference_check(result, expected, scale, dtype):
    ratios = []
    for actual, reference in zip(result, expected, strict=True):
        assert actual.dtype == dtype and actual.shape == reference.shape
        magnitude = scale if actual is result.qfrc_actuator else abs(reference)
        bound = 16 * np.finfo(dtype).eps * (magnitude + 1)
        ratio = abs(actual.astype(float) - reference) / bound
        assert np.all(ratio <= 1), ratio.max()
        ratios.append(ratio.max())


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_trajectory(dtype, nenv):
    rng = np.random.default_rng(92)
    data = _inputs(dtype, nenv)
    shape = data['act'].shape
    data['act'][:] = rng.uniform(-0.4, 0.4, shape)
    data['act_dot'][:] = rng.uniform(-1, 1, shape)
    state = np.stack([data['act'], data['act_dot']]).astype(float)
    for frame in range(16):
        data['ctrl'] = rng.uniform(-2, 2, shape).astype(dtype)
        data['actuator_moment'] = rng.uniform(-1, 1, (nenv, 4, 3)).astype(dtype)
        data['reset'] = (np.arange(nenv) + frame) % 11 == 5
        data['enabled'] = (np.arange(nenv * 4).reshape(shape) + frame) % 5 != 0
        expected, scale = _reference(data, state)
        state = np.stack(expected[:2])
        for value in data.values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
        result = actuator_second_order.run(**data)
        _reference_check(result, expected, scale, dtype)
        held = ~data['enabled'] & ~data['reset'][:, None]
        np.testing.assert_array_equal(result.act[held], data['act'][held])
        np.testing.assert_array_equal(result.act_dot[held], data['act_dot'][held])
        np.testing.assert_array_equal(result.actuator_force[~data['enabled']], 0)
        data.update(act=result.act, act_dot=result.act_dot)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_new_activation_force(dtype):
    data = _inputs(dtype)
    data['damping'][:] = 1
    data['omega'][:] = 2
    data['timestep'] = 0.5
    position = np.full((1, 4), 1 - 2 / np.e)
    velocity = np.full((1, 4), 2 / np.e)
    force = position * data['gain'] + data['bias']
    moment = data['actuator_moment'][0]
    expected = (position, velocity, force, force @ moment)
    _reference_check(actuator_second_order.run(**data), expected, abs(force) @ abs(moment), dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_near_critical(dtype):
    data = _inputs(dtype)
    data['damping'][:] = [np.nextafter(dtype(1), dtype(0)), 1, np.nextafter(dtype(1), dtype(2)), 1]
    data['act_dot'][:] = [-1, 0.5, 1, -0.5]
    data.update(enabled=np.ones((1, 4), bool), reset=np.array([False]))
    expected, scale = _reference(data, np.stack([data['act'], data['act_dot']]).astype(float))
    _reference_check(actuator_second_order.run(**data), expected, scale, dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_saturation_and_release(dtype):
    data = _inputs(dtype)
    data['ctrl'][:] = [3, -3, 3, -3]
    data['actrange'][:] = [-0.25, 0.25]
    data['timestep'] = 0.5
    result = actuator_second_order.run(**data)
    np.testing.assert_array_equal(result.act, [[0.25, -0.25, 0.25, -0.25]])
    np.testing.assert_array_equal(result.act_dot, 0)
    np.testing.assert_array_equal(result.actuator_force, [[0.625, 0.75, -0.0625, -0.25]])
    data.update(act=result.act, act_dot=result.act_dot, timestep=0.125)
    data['ctrl'][:] = 0
    released = actuator_second_order.run(**data)
    assert np.all(abs(released.act) < 0.25)
    assert np.all(released.act_dot * result.act < 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_exact_bounds_and_fixed_drive(dtype):
    data = _inputs(dtype, 2)
    data['actrange'][3] = [0.125, 0.125]
    data['act'][:] = [1, -0.5, 0.25, 0.125]
    data['act_dot'][:] = [[1, -2, 3, 4], [-1, 2, -3, -4]]
    data['timestep'] = 0
    result = actuator_second_order.run(**data)
    np.testing.assert_array_equal(result.act, data['act'])
    np.testing.assert_array_equal(result.act_dot, [[0, 0, 3, 0], [-1, 2, -3, 0]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_project_while_moving_inward(dtype):
    data = _inputs(dtype)
    data['omega'][:] = 1
    data['damping'][:] = 0
    data['ctrl'][:] = [1, -1, 1, -1]
    data['actrange'][:] = [-0.5, 0.5]
    data['timestep'] = dtype(1.5 * np.pi)
    result = actuator_second_order.run(**data)
    np.testing.assert_array_equal(result.act, [[0.5, -0.5, 0.5, -0.5]])
    np.testing.assert_array_equal(result.act_dot, [[-1, 1, -1, 1]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_disabled_reset(dtype):
    data = _inputs(dtype, 3)
    data['act'][:] = 0.5
    data['act_dot'][:] = 1
    data['actrange'][0] = [0.25, 1]
    data['ctrl'][:] = np.nan
    data['actuator_moment'][:] = np.nan
    result = actuator_second_order.run(**data, enabled=False, reset=[False, True, False])
    np.testing.assert_array_equal(result.act[[0, 2]], 0.5)
    np.testing.assert_array_equal(result.act[1], [0.25, 0, 0, 0])
    np.testing.assert_array_equal(result.act_dot[[0, 2]], 1)
    np.testing.assert_array_equal(result.act_dot[1], 0)
    np.testing.assert_array_equal(result.actuator_force, 0)
    np.testing.assert_array_equal(result.qfrc_actuator, 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_steady_state(dtype):
    data = _inputs(dtype)
    data['damping'][3] = 1.5
    data['ctrl'][:] = [0.5, -0.25, 1, -1]
    data['act_dot'][:] = 1
    data['timestep'] = 256
    result = actuator_second_order.run(**data)
    expected = (data['ctrl'].astype(float), np.zeros((1, 4)), np.array([[1.125, 0.75, 0.5, -1]]),
                np.array([[-1.625, -1, 0]]))
    _reference_check(result, expected, np.array([[3.875, 3.5, 3]]), dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('field,value', [('omega', 0), ('damping', -1), ('gain', np.inf), ('bias', np.nan),
                                         ('actrange', [2, 1]), ('timestep', -1), ('reset', 1), ('enabled', 0)])
def test_invalid_parameters(dtype, field, value):
    data = _inputs(dtype)
    if field in ('reset', 'enabled', 'timestep'):
        data[field] = value
    else:
        data[field][0] = value
    with pytest.raises(ValueError):
        actuator_second_order.run(**data)
