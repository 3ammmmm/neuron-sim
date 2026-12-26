"""Exercise raw motor inputs through both NKI and compiled trn2 simulation.

Scalar phasor sums, periodicity and virtual work for motor ripple.
"""

import cmath
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_torque_ripple import reference as numpy_ref
from neuron_sim.actuation.drives.drive_torque_ripple import reference as drive_torque_ripple
from tests.support import compiled


def _case(name, nenv, nu, nv, nh):
    rng = np.random.default_rng(141 + nenv)

    def draw(shape, scale=1.):
        return rng.uniform(-scale, scale, shape).astype(np.float32)

    states = (nenv, nu)
    table = (nu, nh)
    inputs = dict(actuator_moment=draw((nenv, nu, nv)), qvel=draw((nenv, nv)),
                  mechanical_angle=draw(states, np.pi), current=draw(states, 3), base_torque=draw(states, 2),
                  pole_pairs=rng.integers(2, 8, nu), initial_phase=draw(states, 2),
                  orders=rng.integers(1, 12, table), cogging_amplitude=draw(table, .15),
                  cogging_phase=draw(table, np.pi), current_amplitude=draw(table, .05),
                  current_phase=draw(table, np.pi), timestep=np.float32(.01), valid=np.ones(states, bool))
    if name == 'phase_sign':
        inputs['mechanical_angle'].fill(0)
        inputs.update(initial_phase=np.float32(0), valid=True)
        inputs['cogging_phase'].fill(np.pi / 2)
        inputs['current_phase'].fill(-np.pi / 2)
        inputs['current'].fill(-2)
    elif name == 'cycles':
        inputs['mechanical_angle'][:] = np.linspace(-6 * np.pi, 6 * np.pi, nenv)[:, None]
        inputs['initial_phase'] = draw((nu,))
    elif name == 'reverse':
        for field in ('actuator_moment', 'mechanical_angle', 'initial_phase', 'current', 'base_torque', 'qvel'):
            inputs[field][1] = inputs[field][0]
        inputs['qvel'][1] *= -1
    elif name == 'disabled':
        inputs['valid'][::2, 1:] = False
        inputs['valid'][0] = False
        for field in ('actuator_moment', 'mechanical_angle', 'current', 'base_torque'):
            inputs[field][~inputs['valid']] = np.nan
    elif name == 'no_current':
        inputs['current'].fill(0)
    elif name == 'stationary':
        inputs['qvel'].fill(0)
    elif name == 'zero_step':
        inputs['timestep'] = np.float32(0)
    elif name == 'zero_amplitude':
        inputs['cogging_amplitude'].fill(0)
        inputs['current_amplitude'].fill(0)
    return inputs


def _compiled(program, inputs, folder):
    compile_trn2 = compiled.namespace()['compile_trn2']
    nenv, nu = inputs['current'].shape
    packed = dict(inputs)
    for name in ('initial_phase', 'valid', 'pole_pairs'):
        packed[name] = np.broadcast_to(inputs[name], (nenv, nu))
    for name in ('orders', 'cogging_amplitude', 'cogging_phase', 'current_amplitude', 'current_phase', 'timestep'):
        packed[name] = np.broadcast_to(inputs[name], (nenv, *inputs[name].shape))
    batches = []
    for index, args in enumerate(program.batches(SimpleNamespace(nenv=nenv, **packed))):
        path = folder / str(index)
        path.mkdir(parents=True)
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    return tuple(np.concatenate(parts).reshape(len(batches) * 128 * program.G, -1)[:nenv]
                 for parts in zip(*batches, strict=True))


def _check(inputs, actual, level):
    from neuron_sim.actuation.drives.drive_torque_ripple import kernel

    expected = numpy_ref.run(**inputs)
    valid = np.broadcast_to(inputs['valid'], inputs['current'].shape)
    moment = np.where(valid[..., None], inputs['actuator_moment'], 0.).astype(float)
    scales = {'actuator_velocity': np.abs(moment * inputs['qvel'][:, None]).sum(axis=2),
              'qfrc_actuator': np.abs(moment * expected.actuator_force[..., None]).sum(axis=1)}
    ratios, errors = [], []
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        bound = 16 * float(np.finfo(np.float32).eps) * (1 + scales.get(name, np.abs(ref.astype(float))))
        error = np.abs(got.astype(float) - ref)
        ratio = (error / bound).max()
        assert ratio <= 1, (name, ratio)
        inactive = ~valid.any(axis=1) if name == 'qfrc_actuator' else ~valid
        np.testing.assert_array_equal(got[inactive], 0)
        ratios.append(ratio)
        errors.append(error.max())
    return kernel.TorqueRippleResult(*actual)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('name,nenv,nu,nv,nh', [
    ('phase_sign', 1, 1, 1, 1), ('mixed', 129, 3, 2, 4), ('cycles', 97, 2, 3, 5),
    ('reverse', 2, 3, 2, 3), ('disabled', 7, 4, 3, 2), ('no_current', 7, 2, 2, 3),
    ('stationary', 3, 3, 1, 2), ('zero_step', 5, 2, 4, 3), ('zero_amplitude', 7, 3, 2, 4),
    ('empty', 7, 2, 3, 0), ('replace', 7, 3, 2, 4), ('tail', 129, 2, 1, 3),
])
def test_ripple(level, name, nenv, nu, nv, nh, tmp_path):
    from neuron_sim.actuation.drives.drive_torque_ripple import kernel
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _case(name, nenv, nu, nv, nh)
    group = 2 if name == 'tail' else 1
    program = kernel.build(G=group, nu=nu, nv=nv, nh=nh)

    def evaluate(index):
        if level == 'nki':
            with simulator_only(), patch.object(kernel, 'build', return_value=program):
                actual = kernel.run(**inputs, G=group)
        else:
            actual = _compiled(program, inputs, tmp_path / str(index))
        return _check(inputs, actual, level)

    result = evaluate(0)
    if name == 'replace':
        inputs['orders'] += 2
        inputs['cogging_phase'] += .75
        inputs['current_phase'] -= .5
        inputs['cogging_amplitude'] *= -.5
        inputs['current_amplitude'] *= 1.75
        changed = evaluate(1)
        np.testing.assert_array_equal(changed.electrical_angle, result.electrical_angle)
        for field in ('cogging_torque', 'current_ripple'):
            assert not np.array_equal(getattr(changed, field), getattr(result, field))
        inputs['pole_pairs'] += 1
        inputs['initial_phase'] *= -1
        inputs['mechanical_angle'] += .4
        assert not np.array_equal(evaluate(2).electrical_angle, changed.electrical_angle)
    elif name == 'reverse':
        for field in (result.actuator_velocity, result.shaft_power, result.mechanical_work):
            np.testing.assert_array_equal(field[0], -field[1])
    elif name in ('empty', 'zero_amplitude'):
        np.testing.assert_array_equal(result.actuator_force, inputs['base_torque'])
    elif name in ('stationary', 'zero_step'):
        np.testing.assert_array_equal(result.mechanical_work, 0)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_case(dtype, nenv=1):
    rng = np.random.default_rng(41)
    return dict(
        actuator_moment=np.tile(np.array([[1, -0.5], [-1.5, 0], [0.25, 1]], dtype), (nenv, 1, 1)),
        qvel=rng.uniform(-1, 1, (nenv, 2)).astype(dtype),
        mechanical_angle=rng.uniform(-math.pi, math.pi, (nenv, 3)).astype(dtype),
        current=rng.uniform(-3, 3, (nenv, 3)).astype(dtype),
        base_torque=rng.uniform(-2, 2, (nenv, 3)).astype(dtype),
        pole_pairs=np.array([2, 5, 3]), initial_phase=rng.uniform(-2, 2, (nenv, 3)).astype(dtype),
        orders=np.array([[1, 3, 6], [2, 4, 7], [1, 5, 9]]),
        cogging_amplitude=np.array([[.12, -.04, .03], [.08, .05, -.01], [-.1, .02, .01]], dtype),
        cogging_phase=rng.uniform(-math.pi, math.pi, (3, 3)).astype(dtype),
        current_amplitude=np.array([[.03, .02, .01], [-.04, .01, .005], [.05, -.01, .004]], dtype),
        current_phase=rng.uniform(-math.pi, math.pi, (3, 3)).astype(dtype),
        timestep=dtype(.01), valid=np.ones((nenv, 3), bool),
    )


def _compare(actual, expected, scale=None):
    assert actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    bound = 16 * float(np.finfo(actual.dtype).eps) * (scale + 1)
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1
    return ratio


def _reference_check(inputs):
    before = {name: np.copy(value) for name, value in inputs.items()}
    with np.errstate(all='raise'):
        result = drive_torque_ripple.run(**inputs)
    for name, value in inputs.items():
        np.testing.assert_array_equal(value, before[name])
    dtype = inputs['qvel'].dtype
    assert all(field.dtype == dtype for field in result)
    valid = inputs['valid']
    moment = np.where(valid[..., None], inputs['actuator_moment'], 0).astype(float)
    speed = inputs['qvel'].astype(float)
    angle, cogging, ripple, force, velocity = np.zeros((5, *valid.shape))
    for env, motor in np.argwhere(valid):
        index = env, motor
        angle[index] = float(inputs['mechanical_angle'][index]) * int(inputs['pole_pairs'][motor]) + float(
            inputs['initial_phase'][index])
        rotor = cmath.exp(1j * angle[index])

        def spectrum(prefix, motor=motor, rotor=rotor):
            terms = zip(inputs['orders'][motor], inputs[prefix + '_amplitude'][motor],
                        inputs[prefix + '_phase'][motor], strict=True)
            return math.fsum(float(amp) * (rotor ** int(order) * cmath.exp(1j * float(phase))).imag
                             for order, amp, phase in terms)

        cogging[index] = spectrum('cogging')
        ripple[index] = float(inputs['current'][index]) * spectrum('current')
        force[index] = math.fsum([inputs['base_torque'][index], cogging[index], ripple[index]])
        velocity[index] = math.sumprod(moment[index], speed[env])
    load = np.einsum('eij,ei->ej', moment, force)
    power = force * velocity
    step = float(inputs['timestep'])
    generalized_power = (result.qfrc_actuator * inputs['qvel']).sum(axis=1)
    _compare(result.electrical_angle, angle)
    _compare(result.cogging_torque, cogging)
    _compare(result.current_ripple, ripple)
    _compare(result.actuator_force, force)
    _compare(result.actuator_velocity, velocity, np.abs(moment * speed[:, None]).sum(axis=2))
    _compare(result.qfrc_actuator, load, np.abs(moment * force[..., None]).sum(axis=1))
    _compare(result.shaft_power, power)
    _compare(result.mechanical_work, power * step)
    _compare(generalized_power, power.sum(axis=1), np.abs(load * speed).sum(axis=1))
    _compare(result.shaft_power.sum(axis=1), (load * speed).sum(axis=1), np.abs(power).sum(axis=1))
    _compare(result.shaft_power.sum(axis=1), generalized_power.astype(float), np.abs(power).sum(axis=1))
    for name, field in result._asdict().items():
        inactive = ~valid.any(axis=1) if name == 'qfrc_actuator' else ~valid
        np.testing.assert_array_equal(field[inactive], 0)
    return result


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_phases(dtype, nenv):
    _reference_check(_reference_case(dtype, nenv))


def test_pole_pairs(dtype):
    inputs = _reference_case(dtype)
    inputs['initial_phase'].fill(0)
    inputs['mechanical_angle'].fill(math.pi / 4)
    inputs['cogging_phase'].fill(0)
    inputs['cogging_amplitude'][0] = [1, 0, 0]
    result = _reference_check(inputs)
    assert result.cogging_torque[0, 0] == 1


@pytest.mark.parametrize('direction', [-1, 1])
def test_full_turn(dtype, direction):
    inputs = _reference_case(dtype, 257)
    for name in ('initial_phase', 'base_torque', 'current', 'qvel'):
        inputs[name][:] = inputs[name][0]
    inputs['mechanical_angle'][:] = np.linspace(0, direction * math.tau, 257, dtype=dtype)[:, None]
    result = _reference_check(inputs)
    for field in (result.cogging_torque, result.current_ripple, result.actuator_force,
                  result.qfrc_actuator, result.shaft_power, result.mechanical_work):
        _compare(field[-1], field[0].astype(float))


def test_electrical_period(dtype):
    inputs = _reference_case(dtype, 7)
    first = _reference_check(inputs)
    inputs['mechanical_angle'] += (math.tau / inputs['pole_pairs']).astype(dtype)
    second = _reference_check(inputs)
    for name in ('cogging_torque', 'current_ripple', 'actuator_force', 'qfrc_actuator',
                 'shaft_power', 'mechanical_work'):
        _compare(getattr(second, name), getattr(first, name).astype(float))


@pytest.mark.parametrize('sign', [-1, 0, 1])
def test_signed_current_and_speed(dtype, sign):
    inputs = _reference_case(dtype)
    inputs['current'][:] = sign * 2
    inputs['qvel'][:] = [sign, 0]
    result = _reference_check(inputs)
    if not sign:
        assert np.all(result.cogging_torque != 0)
        for field in (result.current_ripple, result.shaft_power, result.mechanical_work):
            np.testing.assert_array_equal(field, 0)


def test_disabled(dtype):
    inputs = _reference_case(dtype, 7)
    inputs['valid'][::2, 1] = False
    inputs['valid'][-1] = False
    for name in ('mechanical_angle', 'current', 'base_torque', 'actuator_moment'):
        inputs[name][~inputs['valid']] = np.nan
    _reference_check(inputs)


@pytest.mark.parametrize('empty', [False, True])
def test_zero_ripple(dtype, empty):
    inputs = _reference_case(dtype, 7)
    if empty:
        for name in ('orders', 'cogging_amplitude', 'current_amplitude', 'cogging_phase', 'current_phase'):
            inputs[name] = inputs[name][:, :0]
    else:
        inputs['cogging_amplitude'].fill(0)
        inputs['current_amplitude'].fill(0)
    result = _reference_check(inputs)
    np.testing.assert_array_equal(result.actuator_force, inputs['base_torque'])
    for field in (result.cogging_torque, result.current_ripple):
        np.testing.assert_array_equal(field, 0)


def test_zero_step(dtype):
    inputs = _reference_case(dtype)
    inputs['timestep'] = dtype(0)
    result = _reference_check(inputs)
    assert np.any(result.shaft_power != 0)
    np.testing.assert_array_equal(result.mechanical_work, 0)


@pytest.mark.parametrize('name,value', [('pole_pairs', 0), ('orders', -1), ('current_phase', np.inf),
                                        ('cogging_amplitude', np.nan), ('timestep', -1)])
def test_invalid_parameters(name, value):
    inputs = _reference_case(np.float32)
    inputs['valid'] = False
    if name == 'timestep':
        inputs[name] = value
    else:
        inputs[name].flat[0] = value
    with pytest.raises(ValueError):
        drive_torque_ripple.run(**inputs)
