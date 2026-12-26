"""Exercise both physical launch paths against all eight outputs.

Closed-form stopping times, kinetic energy differences and thermal feedback.
"""

import math
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.actuation.drives.friction_brake_drive import reference as numpy_ref
from neuron_sim.actuation.drives.friction_brake_drive import reference as friction_brake_drive
from tests.render.export.test_render_basis_exchange import compile_replay

SHAFT = (1, 0, 1, 2)
STATE = ('shaft_velocity', 'temperature', 'dissipated_energy')
LIMIT = 16 * float(np.finfo(np.float32).eps)


def inputs(nenv):
    rng = np.random.default_rng(187 + nenv)

    def array(row):
        return np.tile(np.array(row, np.float32), (nenv, 1))

    return dict(actuator_moment=rng.normal(size=(nenv, 4, 3)).astype(np.float32),
                shaft_velocity=array([-4, 0.5, 0, -2]), inertia=array([2, 1.5, 3, 1]),
                request=array([6, 3, 2, 8]), max_torque=[8, 6, 4, 12], temperature=array([20, 60, 40, 80]),
                dt=0.5, ambient=20, capacity=[1, 2, 4, 8], conductance=[0, 0.001, 2, 24], onset=40, cutoff=80,
                dissipated_energy=array([0, 1, 2, 3]), enabled=np.ones((nenv, 4), bool))


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.friction_brake_drive import kernel as brake

    model = brake.BrakeSpec(SHAFT, 4, 3)
    kernel = brake.build(model)
    assert kernel.writes == numpy_ref.BrakeResult._fields
    if request.param == 'nki':
        def simulate(data):
            result, info = _conv.run_segment(model, data, brake.BINDING.segment)
            assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('friction_brake_drive', 'kernel')
            return result

        yield simulate
    else:
        data = brake.bind(**inputs(7))
        initial, replay = compile_replay(kernel, data, tmp_path_factory.mktemp('brake'))
        for actual, expected in zip(replay(*next(kernel.batches(data))), initial, strict=True):
            np.testing.assert_array_equal(actual, expected, strict=True)
        with patch.object(kernel, 'simulate_batch', new=replay):
            yield kernel.simulate


def check(result, params):
    reference = numpy_ref.run(shaft_id=SHAFT, **params)
    moments = np.where(params['enabled'][..., None], params['actuator_moment'], 0.)
    contributions = moments.astype(float) * reference.actuator_force[..., None]
    frozen = ~params['enabled'] | (params['dt'] == 0)
    worst = 0.
    for name, expected in reference._asdict().items():
        actual = getattr(result, name)
        assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
        np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected), err_msg=name)
        target = expected.astype(float)
        scale = abs(contributions).sum(axis=1) if name == 'qfrc_actuator' else abs(target)
        finite = np.isfinite(target)
        ratio = np.zeros_like(target)
        ratio[finite] = abs(actual[finite] - target[finite]) / (LIMIT * (scale[finite] + 1))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        worst = max(worst, ratio.max())
        exact = (scale == 0) | ~finite
        if name in ('temperature', 'dissipated_energy'):
            exact |= frozen
        if name in STATE:
            exact |= expected == params[name]
        np.testing.assert_array_equal(actual[exact].view(np.uint32), expected[exact].view(np.uint32), err_msg=name)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', ['shared', 'reverse', 'disabled', 'mixed', 'feedback'])
def test_brake(launch, case, nenv):
    from neuron_sim.actuation.drives.friction_brake_drive import kernel as brake

    params = inputs(nenv)
    if case == 'reverse':
        params['shaft_velocity'][:, 1] = -0.25
        params['temperature'][:, 3] = 20
    elif case == 'disabled':
        params['enabled'][:, 0] = False
        params['actuator_moment'][:, 0] = np.nan
        params['request'][:, 0] = np.nan
        params['temperature'][:, 0] = np.nan
        params['dissipated_energy'][:, 0] = np.inf
        params['shaft_velocity'][:, 2] = -0.
    elif case == 'mixed':
        rng = np.random.default_rng(913 + nenv)
        for name, low, high in [('shaft_velocity', -6, 6), ('temperature', 18, 95), ('request', 0, 10),
                                ('inertia', 0.5, 4), ('capacity', 1, 12), ('conductance', 0, 30),
                                ('ambient', 15, 25), ('max_torque', 2, 9), ('onset', 35, 45), ('cutoff', 70, 90)]:
            params[name] = rng.uniform(low, high, (nenv, 4)).astype(np.float32)
        params['enabled'] = rng.random((nenv, 4)) > 0.2
        params['dt'] = 0.37
    elif case == 'feedback':
        params['shaft_velocity'][:, 1] = 10
        params['temperature'][:, 0] = 39
        params['request'][:, 0] = 8
        params['cutoff'] = 70
    for step in range(5 if case == 'feedback' else 1):
        if step:
            params['dt'] = (0.5, 0., 0.5, 0.25)[step - 1]
            params['conductance'] = [4, 0, 1, 3]
            params['request'][:, 2] = 0
        result = launch(brake.bind(**params))
        check(result, params)
        if case == 'shared':
            for field, total in ((result.impulse, -0.75), (result.heat, 0.1875)):
                summed = field[:, [0, 2]].sum(axis=1, dtype=float)
                assert np.all(abs(summed - total) <= LIMIT * (abs(total) + 1))
        if case == 'feedback' and step == 1:
            np.testing.assert_array_equal(result.available_torque[:, 0], 0.)
        if case == 'feedback' and step in (2, 3):
            assert np.all(result.available_torque[:, 0] > 0)
        params.update({name: getattr(result, name) for name in STATE})


def step(dtype, **options):
    params = dict(actuator_moment=np.array([[[2, -1]]], dtype), shaft_id=[0],
                  shaft_velocity=np.array([[4]], dtype), inertia=2, request=np.array([[6]], dtype),
                  max_torque=8, temperature=np.array([[20]], dtype), dt=0.5, ambient=20,
                  capacity=4, conductance=0, onset=40, cutoff=80)
    return friction_brake_drive.run(**(params | options))


def reference_check(actual, expected, dtype, scale=None):
    assert actual.shape == expected.shape and actual.dtype == dtype
    if scale is None:
        scale = np.abs(expected)
    ratio = np.max(np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (scale + 1)))
    assert ratio <= 1
    return ratio


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('speed', [4, -4, 1.5, -1.5, 0.25, -0.25, 0])
def test_stop_without_reversal(dtype, speed):
    result = step(dtype, shaft_velocity=np.array([[speed]], dtype))
    duration = min(0.5, abs(speed) / 3)
    final = speed - math.copysign(3 * duration, speed)
    impulse = 2 * (final - speed)
    loss = speed**2 - final**2
    assert result.shaft_velocity.item() * speed >= 0
    for actual, expected in zip(result, ([[6]], [[impulse]], [[2 * impulse]], [[4 * impulse, -2 * impulse]],
                                         [[final]], [[loss]], [[loss]], [[20 + loss / 4]]), strict=True):
        np.testing.assert_array_equal(actual, np.array(expected, dtype), strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shared_stop_after_fade(dtype):
    result = step(dtype, shaft_id=[0, 0, 0, 0], actuator_moment=np.ones((1, 4, 1), dtype),
                  request=np.array([[2, 8, 9, 10]], dtype), temperature=np.array([[40, 50, 80, 90]], dtype),
                  shaft_velocity=np.array([[-1]], dtype), dissipated_energy=[10, 20, 30, 40])
    np.testing.assert_array_equal(result.available_torque, [[2, 6, 0, 0]])
    np.testing.assert_array_equal(result.impulse, [[0.5, 1.5, 0, 0]])
    np.testing.assert_array_equal(result.actuator_force, [[1, 3, 0, 0]])
    np.testing.assert_array_equal(result.qfrc_actuator, [[4]])
    np.testing.assert_array_equal(result.shaft_velocity, [[0]])
    np.testing.assert_array_equal(result.heat, [[0.25, 0.75, 0, 0]])
    np.testing.assert_array_equal(result.dissipated_energy, [[10.25, 20.75, 30, 40]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_feedback_and_cooling(dtype):
    state = dict(temperature=np.array([[39]], dtype), shaft_velocity=np.array([[10]], dtype),
                 dissipated_energy=np.array([[7]], dtype))
    worst = 0
    for demand in (10, 10, 0, 10):
        start, speed, history = (state[name].item() for name in ('temperature', 'shaft_velocity', 'dissipated_energy'))
        result = step(dtype, **state, conductance=1, request=np.array([[demand]], dtype))
        torque = min(demand, 8, (80 - start) / 5)
        final = speed - torque / 4
        heat = speed**2 - final**2
        equilibrium = 20 + 2 * heat
        end = equilibrium + (start - equilibrium) * math.exp(-0.125)
        for actual, expected in ((result.available_torque, torque), (result.shaft_velocity, final),
                                 (result.heat, heat), (result.dissipated_energy, history + heat),
                                 (result.temperature, end)):
            worst = max(worst, reference_check(actual, np.array([[expected]]), dtype))
        state = {name: getattr(result, name) for name in state}


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shutdown_and_recovery(dtype):
    params = dict(request=np.array([[8]], dtype), cutoff=70, capacity=1)
    hot = step(dtype, **params, shaft_velocity=np.array([[10]], dtype), temperature=np.array([[39]], dtype))
    np.testing.assert_array_equal(hot.temperature, [[75]])
    np.testing.assert_array_equal(hot.shaft_velocity, [[8]])
    cool = step(dtype, **params, shaft_velocity=hot.shaft_velocity, temperature=hot.temperature,
                dissipated_energy=hot.dissipated_energy, conductance=4)
    for field in (cool.available_torque, cool.impulse, cool.heat, cool.qfrc_actuator):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(cool.dissipated_energy, [[36]])
    np.testing.assert_array_equal(cool.shaft_velocity, [[8]])
    reference_check(cool.temperature, np.array([[20 + 55 * math.exp(-2)]]), dtype)
    recovered = step(dtype, **params, shaft_velocity=cool.shaft_velocity, temperature=cool.temperature,
                     dissipated_energy=cool.dissipated_energy)
    np.testing.assert_array_equal(recovered.shaft_velocity, [[6]])
    np.testing.assert_array_equal(recovered.dissipated_energy, [[64]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('dt', [0, 0.5])
def test_disabled_and_zero_duration(dtype, dt):
    start = np.array([[60, 30]], dtype)
    history = np.array([[3, 5]], dtype)
    result = step(dtype, dt=dt, shaft_id=[0, 0], enabled=[False, True], conductance=2,
                  request=np.array([[np.nan, 2]], dtype), actuator_moment=np.array([[[np.nan], [1]]], dtype),
                  temperature=start, dissipated_energy=history)
    np.testing.assert_array_equal(result.impulse, [[0, -2 * dt]])
    np.testing.assert_array_equal(result.qfrc_actuator, [[-2 if dt else 0]])
    np.testing.assert_array_equal(result.shaft_velocity, [[4 - dt]])
    np.testing.assert_array_equal(result.heat, [[0, 3.75 if dt else 0]])
    assert result.temperature[0, 0] == 60 and result.dissipated_energy[0, 0] == 3
    if not dt:
        np.testing.assert_array_equal(result.temperature, start)
        np.testing.assert_array_equal(result.dissipated_energy, history)
    assert not np.shares_memory(result.temperature, start)
    assert not np.shares_memory(result.dissipated_energy, history)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batched_energy_and_budget(dtype, nenv):
    rng = np.random.default_rng(87)
    shaft = np.array([1, 0, 1, 2, 0, 1])
    shape = (nenv, len(shaft))
    velocity = rng.uniform(-4, 4, (nenv, 4)).astype(dtype)
    inertia = rng.uniform(1, 3, velocity.shape).astype(dtype)
    moment = rng.normal(size=(*shape, 3)).astype(dtype)
    request = rng.uniform(0, 9, shape).astype(dtype)
    start = rng.uniform(20, 90, shape).astype(dtype)
    enabled = rng.random(shape) > 0.2
    if nenv > 1:
        enabled[0] = False
    for array in (velocity, inertia, moment, request, start, enabled):
        array.flags.writeable = False
    result = step(dtype, shaft_id=shaft, shaft_velocity=velocity, inertia=inertia, actuator_moment=moment,
                  request=request, temperature=start, enabled=enabled)
    final = velocity.astype(float)
    available = np.zeros(shape)
    impulse = np.zeros(shape)
    heat = np.zeros(shape)
    for row in range(nenv):
        for brake in np.flatnonzero(enabled[row]):
            cap = max(0, min(8, 16 - float(start[row, brake]) / 5))
            available[row, brake] = min(float(request[row, brake]), cap)
        for axis, speed in enumerate(velocity[row].astype(float)):
            members = np.flatnonzero(shaft == axis)
            torque = math.fsum(available[row, members])
            if not torque:
                continue
            mass = float(inertia[row, axis])
            stop_time = abs(speed) * mass / torque
            end = 0 if stop_time <= 0.5 else speed - math.copysign(0.5 * torque / mass, speed)
            final[row, axis] = end
            for brake in members:
                part = available[row, brake] / torque
                impulse[row, brake] = mass * (end - speed) * part
                heat[row, brake] = 0.5 * mass * (speed**2 - end**2) * part
    terms = moment.astype(float) * (2 * impulse[..., None])
    worst = reference_check(result.qfrc_actuator, terms.sum(axis=1), dtype, np.abs(terms).sum(axis=1))
    for actual, reference in ((result.available_torque, available), (result.impulse, impulse),
                              (result.actuator_force, 2 * impulse), (result.shaft_velocity, final),
                              (result.heat, heat), (result.dissipated_energy, heat),
                              (result.temperature, start.astype(float) + heat / 4)):
        worst = max(worst, reference_check(actual, reference, dtype))
    assert np.all(result.shaft_velocity * velocity >= 0)
    assert np.all(np.abs(result.shaft_velocity) <= np.abs(velocity))
    np.testing.assert_array_equal(result.shaft_velocity[final == 0], 0)
    np.testing.assert_array_equal(result.shaft_velocity[final == velocity], velocity[final == velocity])
    np.testing.assert_array_equal(result.temperature[~enabled], start[~enabled])
    np.testing.assert_array_equal(result.impulse[available == 0], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('invalid', [dict(inertia=0), dict(dt=-1), dict(capacity=0), dict(conductance=-1),
                                     dict(cutoff=40), dict(shaft_id=[-1]), dict(shaft_id=[1]), dict(enabled=1),
                                     dict(max_torque=-1), dict(dissipated_energy=-1), dict(dt=np.nan)])
def test_invalid_parameters(dtype, invalid):
    with pytest.raises(ValueError):
        step(dtype, **invalid)
