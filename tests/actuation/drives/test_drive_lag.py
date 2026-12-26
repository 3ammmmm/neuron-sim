"""Exercise the same runtime drive ports in NKI and trn2 compiler simulation, and check closed-form steps and
scalar piecewise solutions for first-order drives."""

import math
from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_lag.reference import run as reference
from neuron_sim.actuation.drives.drive_lag import reference as drive_lag
from tests.support import compiled


@pytest.fixture(scope='module')
def compiler():
    module = compiled.fresh()
    return module


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.drives.drive_lag import kernel as drive

    kernel = drive.build(drive.DriveSpec(4))
    launches = count()

    def launch(data):
        if request.param == 'nki':
            with _testing.simulator_only(), np.errstate(divide='raise', invalid='raise'):
                return kernel.simulate(data)
        compiler = request.getfixturevalue('compiler')
        batches = []
        for args in kernel.batches(data):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            batches.append(outputs)
        return data.replace(**{name: np.concatenate(values).reshape(-1, 4)[:data.nenv]
                               for name, values in zip(kernel.writes, zip(*batches, strict=True), strict=True)})

    return launch


def _parameters():
    return dict(tau_rise=np.array([.125, 1, 0, .5], np.float32),
                tau_release=np.array([2, .25, .5, 0], np.float32),
                ctrlrange=np.array([[-1, 1], [-2, 2], [-1, 1], [-2, 2]], np.float32),
                actrange=np.array([[-2, 2], [-1, 1], [-.5, .75], [-1, 1]], np.float32),
                gain=np.array([2, -1, .5, -2], np.float32),
                bias=np.array([-.25, .5, 1, .125], np.float32))


def _step(execute, act, expected_act, ctrl, dt, params, enabled=True, reset=False):
    from neuron_sim.actuation.drives.drive_lag import kernel as drive

    before = act.copy(), ctrl.copy()
    expected = reference(expected_act, ctrl, dt, **params, enabled=enabled, reset=reset)
    data = drive.bind(act, ctrl, dt, **params, enabled=enabled, reset=reset)
    actual = execute(data)
    for name, target in zip(drive.BINDING.writes, expected, strict=True):
        value = getattr(actual, name)
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        target = target.astype(np.float64)
        ratio = np.abs(value - target) / (16 * np.finfo(np.float32).eps * (1 + np.abs(target)))
        assert ratio.max() <= 1
    np.testing.assert_array_equal(act, before[0])
    np.testing.assert_array_equal(ctrl, before[1])
    start = np.clip(np.where(data.reset, 0, act), *params['actrange'].T)
    target = np.clip(ctrl, *params['ctrlrange'].T)
    direct = np.where(target > start, params['tau_rise'], params['tau_release']) == 0
    held = ~data.enabled | ((dt == 0) & ~direct)
    through = data.enabled & direct
    clipped = np.clip(target, *params['actrange'].T)
    np.testing.assert_array_equal(actual.act[held].view(np.uint32), start[held].view(np.uint32))
    np.testing.assert_array_equal(actual.act[through].view(np.uint32), clipped[through].view(np.uint32))
    np.testing.assert_array_equal(actual.actuator_force[~data.enabled].view(np.uint32), 0)
    for bound in params['actrange'].T:
        np.testing.assert_array_equal(actual.act == bound, expected.act == bound)
    return actual.act, expected.act


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7])
@pytest.mark.parametrize('case', ['mixed', 'zero_dt', 'direct', 'reset', 'disabled', 'tiny', 'limits', 'tail'])
def test_response(execute, nenv, case):
    params = _parameters()
    act = np.tile(np.array([-.25, .25, -.125, .5], np.float32), (nenv, 1))
    ctrl = np.tile(np.array([1, -1, .625, -.75], np.float32), (nenv, 1))
    ctrl[1::2] *= -1
    dt, enabled, reset = .25, True, False
    if case == 'zero_dt':
        dt = 0.
    elif case == 'direct':
        params['tau_rise'][:] = params['tau_release'][:] = 0
        ctrl *= 9
    elif case == 'reset':
        reset = np.arange(nenv) % 2 == 0
        act[reset] = np.nan
        params['actrange'][0] = [.125, .875]
        enabled = np.array([False, True, True, False])
    elif case == 'disabled':
        enabled = False
        ctrl.fill(np.nan)
        act *= 8
    elif case == 'tiny':
        dt = 2.**-33
        act.fill(0)
        params['gain'][0] = 2.**30
        params['bias'][0] = 0
    elif case == 'limits':
        ctrl *= 12
        act *= 10
        params['actrange'][2] = [.375, .375]
    elif case == 'tail':
        dt = 1.125
        params['tau_rise'][0] = .27
        params['tau_release'][1] = .021
    _step(execute, act, act, ctrl, dt, params, enabled, reset)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [7, 129])
def test_five_step_reversal_and_rebind(execute, nenv):
    rng = np.random.default_rng(134)
    params = _parameters()
    act = rng.uniform(-.5, .5, (nenv, 4)).astype(np.float32)
    expected = act.copy()
    for step, dt in enumerate([.25, .125, .5, .0625, .03125]):
        ctrl = rng.uniform(.65, 2.5, act.shape).astype(np.float32) * (-1) ** step
        enabled = rng.random(act.shape) > .2
        ctrl[~enabled] = np.nan
        reset = (np.arange(nenv) % 4 == 0) & (step == 2)
        if step == 2:
            params['tau_rise'], params['tau_release'] = params['tau_release'], params['tau_rise']
            params['gain'] *= -.75
            params['bias'] += .25
            params['ctrlrange'] *= .75
            params['actrange'] *= .875
        act, expected = _step(execute, act, expected, ctrl, dt, params, enabled, reset)


def _model(dtype):
    return dict(
        tau_rise=np.array([0.125, 1, 0, 0.5], dtype),
        tau_release=np.array([2, 0.25, 0.5, 0], dtype),
        ctrlrange=np.array([[-1, 1], [-2, 2], [-1, 1], [-2, 2]], dtype),
        actrange=np.array([[-2, 2], [-1, 1], [-0.5, 0.75], [-1, 1]], dtype),
        gain=np.array([2, -1, 0.5, -2], dtype),
        bias=np.array([-0.25, 0.5, 1, 0.125], dtype),
    )


def _check(result, expected, model, enabled=True):
    dtype = model['gain'].dtype
    force = np.where(enabled, model['gain'] * expected + model['bias'], 0)
    ratios = []
    for actual, ref in zip(result, (expected, force), strict=True):
        assert actual.dtype == dtype and actual.shape == expected.shape
        bound = 16 * np.finfo(dtype).eps * (np.abs(ref) + 1)
        ratios.append(np.max(np.abs(actual.astype(float) - ref) / bound))
    assert np.all(np.array(ratios) <= 1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('initial,target,tau', [(-0.75, -0.25, 0.125), (0.875, 0.25, 2)])
def test_constant_step(dtype, initial, target, tau):
    model = _model(dtype)
    act = np.zeros((1, 4), dtype)
    act[0, 0] = initial
    ctrl = np.zeros_like(act)
    ctrl[0, 0] = target
    for step in range(1, 33):
        result = drive_lag.run(act, ctrl, 0.0625, **model)
        expected = np.zeros(act.shape)
        expected[0, 0] = target + (initial - target) * math.exp(-step * 0.0625 / tau)
        _check(result, expected, model)
        act = result.act


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_small_step(dtype):
    model = _model(dtype)
    model['gain'][0] = 2**30
    act = np.zeros((1, 4), dtype)
    ctrl = np.array([[1, 0, 0, 0]], dtype)
    result = drive_lag.run(act, ctrl, 2**-33, **model)
    expected = np.array([[-math.expm1(-2**-30), 0, 0, 0]])
    _check(result, expected, model)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_step_and_feedthrough(dtype):
    model = _model(dtype)
    act = np.array([[0.25, -0.25, -0.125, 0.25], [0.5, 0.75, 0.5, -0.5]], dtype)
    ctrl = np.array([[1, -1, 0.625, -0.75], [0, 1, -1, 1]], dtype)
    with np.errstate(all='raise'):
        result = drive_lag.run(act, ctrl, 0, **model)
    expected = act.copy()
    expected[0, 2:] = [0.625, -0.75]
    np.testing.assert_array_equal(result.act, expected)
    np.testing.assert_array_equal(result.actuator_force, expected * model['gain'] + model['bias'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_control_then_state_limits(dtype):
    model = _model(dtype)
    act = np.zeros((2, 4), dtype)
    ctrl = np.array([[9, 9, 9, -9], [-9, -9, 9, -9]], dtype)
    result = drive_lag.run(act, ctrl, 0.25, **model)
    expected = np.array([[1 - math.exp(-2), 2 * (1 - math.exp(-0.25)), 0.75, -1],
                         [math.exp(-0.125) - 1, -1, 0.75, -1]])
    _check(result, expected, model)
    np.testing.assert_array_equal(result.act[:, 2:], expected[:, 2:])
    assert result.act[1, 1] == -1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disabled_and_reset(dtype):
    model = _model(dtype)
    act = np.array([[0.25, 0.5, 0.75, 1], [np.nan] * 4], dtype)
    result = drive_lag.run(act, np.full_like(act, np.nan), 1, **model, enabled=False, reset=[False, True])
    np.testing.assert_array_equal(result.act[0], act[0])
    np.testing.assert_array_equal(result.act[1], 0)
    np.testing.assert_array_equal(result.actuator_force, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_piecewise_reversal(dtype, nenv):
    model = _model(dtype)
    rng = np.random.default_rng(34)
    act = rng.uniform(-0.5, 0.5, (nenv, 4)).astype(dtype)
    expected = act.astype(float)
    for step, dt in enumerate([0.25, 0.125, 0.5, 0.0625]):
        ctrl = rng.uniform(0.6, 2.5, act.shape).astype(dtype) * (-1) ** step
        enabled = rng.random(act.shape) > 0.2
        reset = (np.arange(nenv) % 4 == 0) & (step == 2)
        ctrl[~enabled] = np.nan
        before = act.copy(), ctrl.copy()
        result = drive_lag.run(act, ctrl, dt, **model, enabled=enabled, reset=reset)
        np.testing.assert_array_equal(act, before[0])
        np.testing.assert_array_equal(ctrl, before[1])
        np.testing.assert_array_equal(result.actuator_force[~enabled], 0)
        held = ~enabled & ~reset[:, None]
        np.testing.assert_array_equal(result.act[held], act[held])
        expected[reset] = 0
        for env, drive in zip(*np.nonzero(enabled), strict=True):
            low, high = model['ctrlrange'][drive]
            target = float(min(high, max(low, ctrl[env, drive])))
            start = expected[env, drive]
            times = model['tau_release'] if start > target else model['tau_rise']
            tau = float(times[drive])
            decay = math.exp(-dt / tau) if tau else 0
            value = decay * start + (1 - decay) * target
            low, high = model['actrange'][drive]
            expected[env, drive] = min(float(high), max(float(low), value))
        _check(result, expected, model, enabled)
        act = result.act


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field,value', [('tau_rise', -1), ('tau_release', np.nan), ('ctrlrange', 3),
                                         ('actrange', 3), ('gain', np.inf), ('bias', np.nan)])
def test_invalid_model_even_when_disabled(dtype, field, value):
    model = _model(dtype)
    model[field].flat[0] = value
    act = np.zeros((1, 4), dtype)
    with pytest.raises(ValueError):
        drive_lag.run(act, act, 0.1, **model, enabled=False)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('dt', [-1, np.inf, np.nan, [1]])
def test_invalid_timestep(dtype, dt):
    act = np.zeros((1, 4), dtype)
    with pytest.raises(ValueError):
        drive_lag.run(act, act, dt, **_model(dtype))
