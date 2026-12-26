"""Independent vertex enumeration for the common-shaft loss problem."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_loss_dispatch import reference as drive_loss_dispatch
from neuron_sim.actuation.drives.drive_loss_dispatch import reference as numpy_ref
from tests.support import compiled


def _vertices(goal, speed, knots, losses, drive, regen, low, high, enabled, actual):
    """Fix all but one motor at knots or bounds; solve balance for the last."""
    axes, costs = [], []
    for motor, grid in enumerate(knots):
        if not enabled[motor]:
            axes.append(np.array([0.]))
            costs.append(np.array([0.]))
            continue
        torque = np.unique(np.clip(grid, low[motor], high[motor]))
        power = torque * speed
        output = torque.copy()
        if speed:
            output = np.where(power > 0, power * drive[motor], power / regen[motor]) / speed
        axes.append(output)
        costs.append(np.interp(torque, grid, losses[motor]) + power - output * speed)

    floor, ceiling = sum(axis[0] for axis in axes), sum(axis[-1] for axis in axes)
    target = np.clip(goal, floor, ceiling)
    optimum = np.inf
    if target == floor or target == ceiling:
        endpoint = 0 if target == floor else -1
        optimum = sum(curve[endpoint] for curve in costs)
    for free, axis in enumerate(axes):
        fixed = [motor for motor in range(len(axes)) if motor != free]
        for choice in product(*(range(len(axes[motor])) for motor in fixed)):
            active = list(zip(fixed, choice, strict=True))
            rest = target - sum(axes[motor][idx] for motor, idx in active)
            if axis[0] <= rest <= axis[-1]:
                value = sum(costs[motor][idx] for motor, idx in active)
                optimum = min(optimum, value + np.interp(rest, axis, costs[free]))
    assert np.isfinite(optimum)
    output = np.where(actual * speed > 0, actual * drive, actual / regen) if speed else actual
    internal = sum(np.interp(actual[motor], grid, losses[motor]) for motor, grid in enumerate(knots) if enabled[motor])
    return target, optimum, output, internal + speed * sum(actual - output)


def _reference_check(load, velocity, knots, losses, drive, regen, low, high, enabled):
    args = (load, velocity, knots, losses, drive, regen, low, high, enabled)
    before = [np.copy(value) for value in args]
    with np.errstate(all='raise'):
        result = drive_loss_dispatch.run(*args)
    for value, original in zip(args, before, strict=True):
        np.testing.assert_array_equal(value, original)
    shape = (len(load), len(knots))
    for field in result:
        assert field.dtype == load.dtype and np.isfinite(field).all()
    torque, loss, delivered, unmet = (value.astype(float) for value in result)
    assert torque.shape == shape and loss.shape == delivered.shape == unmet.shape == load.shape
    drive, regen, low, high, enabled = (np.broadcast_to(value, shape) for value in args[4:])
    assert np.all((low <= torque) & (torque <= high))
    np.testing.assert_array_equal(torque[~enabled], 0)
    peak = 0.
    for env, goal in enumerate(load.astype(float)):
        target, optimum, terms, realized = _vertices(
            goal, float(velocity[env]), knots.astype(float), losses.astype(float), drive[env].astype(float),
            regen[env].astype(float), low[env].astype(float), high[env].astype(float), enabled[env], torque[env],
        )
        for got, expected, scale in (
            (loss[env], optimum, abs(optimum)), (realized, optimum, abs(optimum)),
            (delivered[env], target, abs(target)), (sum(terms), target, abs(target)),
            (unmet[env], goal - target, abs(goal) + abs(target)),
        ):
            ratio = abs(got - expected) / (16 * np.finfo(load.dtype).eps * (scale + 1))
            assert ratio <= 1, (env, got, expected, ratio)
            peak = max(peak, ratio)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_active_sets(dtype, nenv):
    rng = np.random.default_rng(901)
    shape = (nenv, 3)
    knots = np.array([[-4, -1, 0, 1, 4], [-4, -2, 0, 1, 4], [-4, -1, 0, 2, 4]], dtype)
    losses = np.array([[11, 2, 1, 2, 8], [10, 2, 0, 2, 14], [17, 2, 0, 1, 7]], dtype)
    load = rng.uniform(-9, 9, nenv).astype(dtype)
    speed = rng.uniform(-4, 4, nenv).astype(dtype)
    drive = rng.uniform(.55, 1, shape).astype(dtype)
    regen = rng.uniform(.55, 1, shape).astype(dtype)
    low = -rng.uniform(0, 4, shape).astype(dtype)
    high = rng.uniform(0, 4, shape).astype(dtype)
    enabled = rng.random(shape) > .2
    result = _reference_check(load, speed, knots, losses, drive, regen, low, high, enabled)
    order = rng.permutation(nenv)
    shuffled = drive_loss_dispatch.run(load[order], speed[order], knots, losses, drive[order], regen[order],
                                       low[order], high[order], enabled[order])
    for field, original in zip(shuffled, result, strict=True):
        np.testing.assert_array_equal(field, original[order])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sign', [-1, 1])
def test_reversal_and_limits(dtype, sign):
    load = sign * np.array([0, 1, 2, 5, -2, -5, -10], dtype)
    speed = np.full_like(load, sign * 2)
    knots = np.array([[-4, 0, 4], [-4, 0, 4]], dtype)
    losses = np.array([[0, 0, 0], [4, 0, 4]], dtype)
    result = _reference_check(load, speed, knots, losses, [.5, 1], [.5, 1], [-2, -3], [2, 3], True)
    np.testing.assert_array_equal(result.drive_torque, sign * np.array([
        [0, 0], [0, 1], [0, 2], [2, 3], [-1, 0], [-2, -1], [-2, -3],
    ]))
    np.testing.assert_array_equal(result.unmet, sign * np.array([0, 0, 0, 1, 0, 0, -3]))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sign', [-1, 1])
def test_equal_cost_dropout(dtype, sign):
    load = sign * np.array([1, 2, 3, 3, 4, 1, 0], dtype)
    knots = np.tile(np.array([-3, -1, 0, 1, 3], dtype), (3, 1))
    enabled = np.ones((len(load), 3), bool)
    enabled[3, 0] = False
    enabled[4, 1] = False
    enabled[5] = False
    result = _reference_check(load, load * 0, knots, abs(knots) + 1, .4, .8, -2, 2, enabled)
    np.testing.assert_array_equal(result.drive_torque, sign * np.array([
        [1, 0, 0], [2, 0, 0], [2, 1, 0], [0, 2, 1], [2, 0, 2], [0, 0, 0], [0, 0, 0],
    ]))
    np.testing.assert_array_equal(result.total_loss, [4, 5, 6, 5, 6, 0, 3])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shifted_minimum(dtype):
    knots = np.array([[-3, 0, 1, 3], [-3, -1, 0, 3]], dtype)
    losses = np.array([[11, 2, 0, 4], [4, 0, 1, 10]], dtype)
    load = np.array([0, -1, 1, 2], dtype)
    result = _reference_check(load, load * 0, knots, losses, 1, 1, -3, 3, True)
    np.testing.assert_array_equal(result.drive_torque, [[1, -1], [0, -1], [1, 0], [2, 0]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_asymmetric_boundary(dtype):
    load = np.array([-5, -1, 0, .5, 4], dtype)
    knots = np.tile(np.array([-4, 0, 4], dtype), (2, 1))
    result = _reference_check(load, np.ones_like(load), knots, abs(knots), .5, .5, [-.5, 0], [0, 1], True)
    np.testing.assert_array_equal(result.drive_torque, [[-.5, 0], [-.5, 0], [0, 0], [0, 1], [0, 1]])
    np.testing.assert_array_equal(result.delivered, [-1, -1, 0, .5, .5])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_load_side_marginals(dtype):
    load = np.array([1, 3, -1, -5], dtype)
    knots = np.tile(np.array([-2, 0, 2], dtype), (2, 1))
    losses = np.array([[6, 0, 2], [5, 0, 5]], dtype)
    result = _reference_check(load, np.ones_like(load), knots, losses, [.5, 1], [.5, 1], -2, 2, True)
    np.testing.assert_array_equal(result.drive_torque, [[0, 1], [2, 2], [-.5, 0], [-2, -1]])
    np.testing.assert_array_equal(result.total_loss, [2.5, 8, 2, 10.5])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_nonconvex_after_transmission(dtype):
    load = np.array([1], dtype)
    with pytest.raises(ValueError, match='load-side'):
        drive_loss_dispatch.run(load, load, [[-1, 0, 1]], [[6, 3, 0]], .5, .5, -1, 1, True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('field', 'bad'), [
    ('load', [np.nan]), ('velocity', [np.inf]), ('velocity', [[1]]), ('torque_knots', [[-1, 0, 0]]),
    ('torque_knots', [[-1, .5, 1]]), ('loss_knots', [[2, 3, 1]]), ('loss_knots', [[1, -1, 1]]),
    ('loss_knots', [[1, 0]]), ('lower', -2), ('lower', .1), ('upper', 2), ('upper', -.1),
    ('drive_efficiency', 0), ('drive_efficiency', np.nan), ('regen_efficiency', 1.01), ('regen_efficiency', -1),
    ('enabled', 1), ('enabled', [True, False]),
])
def test_invalid_even_when_disabled(dtype, field, bad):
    args = dict(load=np.array([1], dtype), velocity=np.array([1], dtype), torque_knots=[[-1, 0, 1]],
                loss_knots=[[1, 0, 1]], drive_efficiency=1, regen_efficiency=1, lower=-1, upper=1, enabled=False)
    args[field] = np.array(bad, dtype) if field in ('load', 'velocity') else bad
    with pytest.raises(ValueError):
        drive_loss_dispatch.run(**args)


def _case(case, size):
    load = np.resize(np.array([-5, -10, -2, 0, 1, 2, 5], np.float32), size)
    shape = (size, 2)
    data = dict(load=load, velocity=np.full_like(load, 2), torque_knots=np.tile([-4, 0, 4], (2, 1)),
                loss_knots=[[0, 0, 0], [4, 0, 4]], drive_efficiency=[.5, 1], regen_efficiency=[.5, 1],
                lower=[-2, -3], upper=[2, 3], enabled=np.ones(shape, bool))
    if case == 'ties':
        knots = np.tile([-3, -1, 0, 1, 3], (2, 1))
        data.update(velocity=load * 0, torque_knots=knots, loss_knots=abs(knots) + 1, lower=-2, upper=2)
        data['enabled'][1, 0] = False
        data['enabled'][2] = False
    elif case == 'shifted':
        data.update(velocity=load * 0, torque_knots=[[-3, 0, 1, 3], [-3, -1, 0, 3]],
                    loss_knots=[[11, 2, 0, 4], [4, 0, 1, 10]], lower=-3, upper=3)
    elif case == 'tail':
        rng = np.random.default_rng(199)
        shape = (size, 3)

        def sample(low, high, dims=shape):
            return rng.uniform(low, high, dims).astype(np.float32)

        data.update(load=sample(-9, 9, size), velocity=sample(-4, 4, size),
                    torque_knots=[[-4, -1, 0, 1, 4], [-4, -2, 0, 1, 4], [-4, -1, 0, 2, 4]],
                    loss_knots=[[11, 2, 1, 2, 8], [10, 2, 0, 2, 14], [17, 2, 0, 1, 7]],
                    drive_efficiency=sample(.55, 1), regen_efficiency=sample(.55, 1),
                    lower=sample(-4, 0), upper=sample(0, 4), enabled=rng.random(shape) > .2)
    elif case == 'invalid':
        data['loss_knots'] = [[24, 12, 0], [4, 0, 4]]
        data['load'][1] = np.nan
        data['velocity'][2] = np.inf
        data['enabled'][3] = False
        data['drive_efficiency'] = np.ones(shape, np.float32)
        data['drive_efficiency'][3, 1] = 0
        data['regen_efficiency'] = np.ones(shape, np.float32)
        data['regen_efficiency'][4, 0] = 1.1
        data['lower'] = np.full(shape, -2, np.float32)
        data['lower'][5, 0] = -5
        data['drive_efficiency'][6, 0] = data['regen_efficiency'][6, 0] = .5
    return data


def _launch(kernel, data, level, folder):
    size = len(data['load'])
    fields = {}
    for name, shape in zip(kernel.reads, kernel.shapes, strict=True):
        tail = shape[2:] if name.endswith('_knots') else () if name in ('load', 'velocity') else (shape[2],)
        fields[name] = np.broadcast_to(data[name], (size, *tail))
    if level == 'trn2':
        compiler = compiled.fresh()
    chunks = []
    for index, args in enumerate(kernel.batches(SimpleNamespace(nenv=size, **fields))):
        if level == 'nki':
            outputs = kernel.simulate_batch(*args)
        else:
            path = folder / str(index)
            path.mkdir(parents=True)
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(path),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
        assert outputs[-1].dtype == np.int32
        chunks.append([array.reshape(128 * kernel.G, -1) for array in outputs])
    return {name: np.concatenate(parts)[:size].reshape((size, -1) if name == 'drive_torque' else (size,))
            for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True)}


def _kernel_check(result, data, invalid):
    np.testing.assert_array_equal(result['invalid'], invalid)
    valid = ~invalid
    inputs = {name: value[valid] if isinstance(value, np.ndarray) and not name.endswith('_knots') else value
              for name, value in data.items()}
    expected = numpy_ref.run(**inputs)
    for name, reference in expected._asdict().items():
        np.testing.assert_array_equal(result[name][invalid], 0)
        actual = result[name][valid]
        assert actual.dtype == reference.dtype == np.float32
        error = abs(actual.astype(np.float64) - reference)
        scale = abs(reference.astype(np.float64))
        if name == 'unmet':
            scale = abs(inputs['load'].astype(np.float64)) + abs(expected.delivered.astype(np.float64))
        ratio = error / (16 * np.finfo(np.float32).eps * (scale + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, actual[worst], reference[worst])
    torque = expected.drive_torque
    fixed = (torque == inputs['lower']) | (torque == inputs['upper']) | ~inputs['enabled']
    np.testing.assert_array_equal(result['drive_torque'][valid][fixed], torque[fixed])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize(('case', 'size'), [('regen', 1), ('limits', 7), ('ties', 7), ('shifted', 7),
                                         ('dynamic', 7), ('tail', 129), ('invalid', 8)])
def test_dispatch(level, case, size, tmp_path):
    from neuron_sim.actuation.drives.drive_loss_dispatch import kernel as dispatch

    data = _case(case, size)
    nu, nknot = np.shape(data['torque_knots'])
    kernel = dispatch.build(nu=nu, nknot=nknot)
    invalid = np.zeros(size, bool)
    if case == 'invalid':
        invalid[1:7] = True
        for index in np.flatnonzero(invalid):
            with pytest.raises(ValueError):
                numpy_ref.run(**{name: value[index:index+1]
                                 if isinstance(value, np.ndarray) and not name.endswith('_knots') else value
                                 for name, value in data.items()})
    result = _launch(kernel, data, level, tmp_path / 'initial')
    _kernel_check(result, data, invalid)
    if case == 'regen':
        np.testing.assert_array_equal(result['drive_torque'], [[-2, -1]])
    if case == 'limits':
        np.testing.assert_array_equal(result['unmet'], [0, -3, 0, 0, 0, 0, 1])
    if case == 'ties':
        np.testing.assert_array_equal(result['drive_torque'],
                                      [[-2, -2], [0, -2], [0, 0], [0, 0], [1, 0], [2, 0], [2, 2]])
    if case == 'dynamic':
        data.update(load=-data['load'], velocity=-data['velocity'], drive_efficiency=[.8, .6],
                    regen_efficiency=[.75, .9], lower=[-.5, 0], upper=[1, 3], loss_knots=[[4, 0, 8], [2, 0, 2]])
        data['enabled'][::2, 1] = False
        changed = _launch(kernel, data, level, tmp_path / 'changed')
        _kernel_check(changed, data, invalid)
        assert not np.array_equal(result['drive_torque'], changed['drive_torque'])


@pytest.mark.simulator
def test_nki_detect_missing_prefix(monkeypatch, tmp_path):
    from neuron_sim.actuation.drives.drive_loss_dispatch import kernel as dispatch

    monkeypatch.setattr(dispatch, '_prefix', lambda cx, cost, capacity, forward: cx.binary('fill', cost, 0.))
    data = _case('ties', 7)
    result = _launch(dispatch.build(nu=2, nknot=5), data, 'nki', tmp_path)
    with pytest.raises(AssertionError, match='drive_torque'):
        _kernel_check(result, data, np.zeros(7, bool))
