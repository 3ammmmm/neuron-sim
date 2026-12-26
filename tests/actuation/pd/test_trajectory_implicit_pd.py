"""Analytic piecewise cubics and independent end-state balance equations.

Check both execution paths against the reference, including the actual selected segment.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.trajectory_implicit_pd import reference as trajectory_implicit_pd
from neuron_sim.actuation.pd.trajectory_implicit_pd import reference as numpy_ref


def _polynomial(time):
    pos = np.array([1., -2.]) + time * np.array([0.5, 1.])
    vel = np.array([0.5, 1.])
    acc = np.zeros(2)
    for knot, quadratic, cubic in [(0, [1, -1], [-0.5, 0.25]), (1, [-2, 1], [1, -0.5]),
                                   (1.5, [1, 2], [-0.25, 0.5])]:
        if time >= knot:
            delta = time - knot
            quadratic, cubic = np.array(quadratic), np.array(cubic)
            pos += quadratic * delta**2 + cubic * delta**3
            vel += 2 * quadratic * delta + 3 * cubic * delta**2
            acc += 2 * quadratic + 6 * cubic * delta
    return pos, vel, acc


def _inputs(dtype, times):
    keys = np.array([0, 1, 1.5, 3], dtype=dtype)
    positions, velocities, _ = np.stack([_polynomial(float(time)) for time in keys], axis=1)
    rows = np.arange(len(times))
    scale = (1 + rows % 5 / 8).astype(dtype)
    return dict(
        key_time=keys, key_qpos=positions.astype(dtype), key_qvel=velocities.astype(dtype),
        time=np.asarray(times, dtype=dtype), timestep=scale / 8,
        inertia=scale[:, None, None] * np.array([[3, -1], [-1, 2]], dtype=dtype),
        qpos=np.array([0.25, -1], dtype=dtype) * scale[:, None],
        qvel=np.array([-1, 0.5], dtype=dtype) * scale[:, None],
        kp=np.array([4, 2], dtype=dtype), kd=np.array([1, 3], dtype=dtype),
        enabled=np.ones((len(times), 2), dtype=bool), qfrc_applied=np.array([1, -2], dtype=dtype),
        force_min=np.array([-100, -100], dtype=dtype), force_max=np.array([100, 100], dtype=dtype),
    )


def _reference(inputs, row):
    time = float(inputs['time'][row])
    pos, vel, acc = _polynomial(min(3., max(0., time)))
    if time < 0 or time >= 3:
        vel.fill(0)
        acc.fill(0)
    mass = inputs['inertia'][row].astype(float)
    step = float(inputs['timestep'][row])
    enabled = inputs['enabled'][row]
    load = inputs['qfrc_applied'].astype(float)
    stiffness = np.diag(inputs['kp'] * enabled)
    damping = np.diag(inputs['kd'] * enabled)
    identity = np.eye(2)
    zero = np.zeros_like(identity)
    system = np.block([[identity, -step * identity, zero],
                       [zero, mass, -step * identity],
                       [stiffness, damping, identity]])
    rhs = np.concatenate([inputs['qpos'][row], mass @ inputs['qvel'][row] + step * load,
                          enabled * (mass @ acc) + stiffness @ pos + damping @ vel])
    raw = np.linalg.solve(system, rhs)[-2:]
    force = np.where(enabled, np.maximum(inputs['force_min'], np.minimum(inputs['force_max'], raw)), 0)
    return pos, vel, acc, raw, force, np.linalg.solve(mass, force + load)


def _check(inputs):
    expected = np.stack([_reference(inputs, row) for row in range(len(inputs['time']))], axis=1)
    result = trajectory_implicit_pd.step(**inputs)
    dtype = inputs['inertia'].dtype
    for actual, reference in zip(result, expected, strict=True):
        assert actual.dtype == dtype and actual.shape == reference.shape
    ratio = np.abs(np.stack(result) - expected) / ((1 + np.abs(expected)) * 16 * np.finfo(dtype).eps)
    assert ratio.max() <= 1, ratio.max(axis=(1, 2))
    hold = (inputs['time'] < 0) | (inputs['time'] >= 3)
    np.testing.assert_array_equal(np.stack(result[:3])[:, hold], expected[:3, hold])
    np.testing.assert_array_equal(np.stack(result[3:5])[:, ~inputs['enabled']], 0)
    for bound in ('force_min', 'force_max'):
        limit = np.broadcast_to(inputs[bound], result[4].shape)
        saturated = expected[4] == limit
        np.testing.assert_array_equal(result[4][saturated], limit[saturated])
    return result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize('time', [-2, 0, 0.375, 1, 1.25, 1.5, 2.75, 3, 6])
def test_segment_and_hold(dtype, time):
    _check(_inputs(dtype, [time]))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_mixed_clocks(dtype):
    rows = np.arange(129)
    inputs = _inputs(dtype, ((rows * 47) % 129 - 12) / 32)
    inputs['enabled'][:, 0] = rows % 3 != 0
    inputs['enabled'][:, 1] = rows % 5 != 0
    inputs['force_min'][:] = [-3, -4]
    inputs['force_max'][:] = [2, 3]
    _check(inputs)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_reference_cross_knots(dtype):
    inputs = _inputs(dtype, [0.9375, 1.4375, 2.9375])
    *_, qacc = _check(inputs)
    inputs['qvel'] += inputs['timestep'][:, None] * qacc
    inputs['qpos'] += inputs['timestep'][:, None] * inputs['qvel']
    inputs['time'] += inputs['timestep']
    _check(inputs)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_feedforward_only(dtype):
    inputs = _inputs(dtype, [0.25, 1.125, 2])
    for name in ('kp', 'kd', 'qfrc_applied'):
        inputs[name].fill(0)
    _, _, target, raw, force, _ = _check(inputs)
    np.testing.assert_array_equal(raw, force)
    np.testing.assert_array_equal(raw, (inputs['inertia'] @ target[..., None])[..., 0])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_disabled_limit_excludes_zero(dtype):
    inputs = _inputs(dtype, [0.25, 2])
    inputs['enabled'][:] = [[False, True], [False, False]]
    inputs['force_min'][0] = 2
    *_, qacc = _check(inputs)
    assert qacc[0, 0] != 0 and qacc[1, 1] != 0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_clipping_changes_both_axes(dtype):
    inputs = _inputs(dtype, [0.25])
    *_, unlimited = _check(inputs)
    inputs['force_max'][0] = 1
    *_, raw, force, qacc = _check(inputs)
    assert raw[0, 0] > force[0, 0] and raw[0, 1] == force[0, 1]
    assert np.all(qacc != unlimited)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize('times', [[1], [0, 1, 1, 3], [0, 2, 1, 3], [0, 1, np.nan, 3]])
def test_invalid_keys(dtype, times):
    inputs = _inputs(dtype, [1])
    inputs['key_time'] = times
    with pytest.raises(ValueError, match='strictly increasing'):
        trajectory_implicit_pd.step(**inputs)


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.actuation.pd.trajectory_implicit_pd import kernel as device

    return device.build(nv=2, nkey=4)


def _compiled(kernel, data, directory):
    from tests.support import compiled

    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        folder = directory / str(batch)
        folder.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        for name, tile in zip(kernel.writes, outputs, strict=True):
            host = getattr(data, name)
            assert tile.dtype == host.dtype
            assert tile.shape == (128, kernel.G, 1, host.shape[1] if host.ndim == 2 else 1)
        chunks.append(outputs)
    result = {}
    for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        shape = getattr(data, name).shape
        result[name] = np.concatenate(parts).reshape(-1, *shape[1:])[:data.nenv]
    return data.replace(**result)


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, tmp_path):
    from neuron_sim.actuation.pd.trajectory_implicit_pd import kernel as device

    calls = 0

    def check(kernel, inputs):
        nonlocal calls
        data = device.bind(**inputs)
        expected = numpy_ref.step(**inputs)
        if request.param == 'level1':
            result = kernel.simulate(data)
        else:
            result = _compiled(kernel, data, tmp_path / str(calls))
        calls += 1
        interval = np.searchsorted(inputs['key_time'], data.time, side='right') - 1
        np.testing.assert_array_equal(result.interval, interval.astype(np.int32), strict=True)
        hold = (interval < 0) | (interval == len(inputs['key_time']) - 1)
        for name, reference in zip(kernel.writes[:-1], expected, strict=True):
            actual = getattr(result, name)
            assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
            ratio = np.abs(actual.astype(float) - reference) / ((1 + np.abs(reference.astype(float)))
                                                               * 16 * np.finfo(np.float32).eps)
            assert ratio.max() <= 1, (name, ratio.argmax())
            if name.startswith('target_'):
                np.testing.assert_array_equal(actual[hold], reference[hold])
            if name in ('unlimited_force', 'actuator_force'):
                np.testing.assert_array_equal(actual[~data.enabled], 0)
        for limit in (data.force_min, data.force_max):
            clipped = data.enabled & (expected[4] == limit)
            np.testing.assert_array_equal(result.actuator_force[clipped], limit[clipped])
        return result

    return check


@pytest.mark.parametrize('times', [[0.375], [-2, 0, 1, 1.5, 2.75, 3, 6]])
def test_knots_and_holds(run, kernel, times):
    run(kernel, _inputs(np.float32, times))


def test_tail_and_masks(run, kernel):
    rows = np.arange(129)
    inputs = _inputs(np.float32, ((rows * 47) % 129 - 12) / 32)
    inputs['enabled'][:, 0] = rows % 3 != 0
    inputs['enabled'][:, 1] = rows % 5 != 0
    inputs['force_min'][:] = [1, -4]
    inputs['force_max'][:] = [2, 3]
    result = run(kernel, inputs)
    assert result.interval[-1] != result.interval[0]
    assert np.any(result.actuator_force != result.unlimited_force)


def test_kernel_cross_knots(run, kernel):
    inputs = _inputs(np.float32, [0.9375, 1.4375, 2.9375])
    first = run(kernel, inputs)
    inputs['qvel'] += inputs['timestep'][:, None] * first.qacc
    inputs['qpos'] += inputs['timestep'][:, None] * inputs['qvel']
    inputs['time'] += inputs['timestep']
    second = run(kernel, inputs)
    np.testing.assert_array_equal(second.interval, first.interval + 1)


def test_rebind(run, kernel):
    inputs = _inputs(np.float32, [0.25, 1.125, 2])
    first = run(kernel, inputs)
    inputs['key_time'][:] = [-0.25, 0.75, 1.75, 3.25]
    inputs['key_qpos'][1] += [0.5, -1]
    inputs['key_qvel'][2] += [-0.5, 0.25]
    inputs['inertia'][:] = [[2, 0.5], [0.5, 4]]
    inputs['force_min'][:] = [-1, -2]
    inputs['force_max'][:] = [1, 2]
    second = run(kernel, inputs)
    for name in kernel.writes[:-1]:
        assert np.any(getattr(first, name) != getattr(second, name))


def test_feedforward(run, kernel):
    inputs = _inputs(np.float32, [0.25, 1.125, 2])
    for name in ('kp', 'kd', 'qfrc_applied'):
        inputs[name].fill(0)
    result = run(kernel, inputs)
    np.testing.assert_array_equal(result.unlimited_force, result.actuator_force)
    np.testing.assert_array_equal(result.unlimited_force, (inputs['inertia'] @ result.target_qacc[..., None])[..., 0])


def test_clipped_response(run, kernel):
    inputs = _inputs(np.float32, [0.25])
    first = run(kernel, inputs)
    inputs['force_max'][0] = 1
    second = run(kernel, inputs)
    np.testing.assert_array_equal(first.unlimited_force, second.unlimited_force)
    assert np.all(first.qacc != second.qacc)


@pytest.mark.simulator
def test_scalar_two_keys(run):
    from neuron_sim.actuation.pd.trajectory_implicit_pd import kernel as device

    inputs = dict(inertia=np.full((7, 1, 1), 2, np.float32), qpos=0., qvel=0., time=[-1, 0, .25, .5, .75, 1, 2],
                  key_time=[0, 1], key_qpos=[[0], [1]], key_qvel=[[0], [0]], kp=3., kd=1., timestep=.125)
    run(device.build(nv=1, nkey=2, G=2), inputs)
