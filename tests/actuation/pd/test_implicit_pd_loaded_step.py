"""Check loaded PD against the independent generalized-inertia solve, then the kernel against the reference.

The kernel tests exercise the loaded drive binding on NKI and compiled trn2 batches.
"""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import loader
from neuron_sim.actuation.pd.implicit_pd_loaded_step import static as schema
from neuron_sim.actuation.pd.implicit_pd_loaded_step import reference as implicit_pd_loaded_step
from neuron_sim.actuation.pd.implicit_pd_step import reference as implicit_pd_step
from neuron_sim.actuation.core.transmission import reference as transmission
from neuron_sim.actuation.pd.transmission_pd import reference as transmission_pd
from neuron_sim.types import make_data_class
from tests.actuation.pd.test_implicit_pd_step import _case as drive_case
from tests.actuation.pd.test_implicit_pd_step import _compiled, _fixture
from tests.support import fixtures as testing
from tests.support.cases.pd_step_reference import pd_case

BOUND = 16 * np.finfo(np.float32).eps
CASES = ('first', 'soft', 'nominal', 'stiff', 'switch', 'limit', 'speed', 'reverse',
         'mixed', 'fixed', 'group', 'global', 'orientation', 'gainless', 'joint')
RESPONSES = {'soft': .125, 'nominal': .5, 'stiff': 1.25}


def _case(dtype, nenv=1, limited=False):
    case = pd_case('varying', nenv, dtype)
    if limited:
        case.model.actuator_forcelimited[0] = True
        case.model.actuator_forcerange[0] = [-1, 1]
    model = loader.put_model(case.model).cast(dtype)
    ports = schema.fields(model)
    data = make_data_class((*ports, 'qpos'))(nenv, dtype, qpos=case.qpos, **{
        name: np.zeros((nenv, *shape), kind) for name, (shape, kind) in ports.items()
    })
    data.mass_response[:] = .5
    data.pd_enabled[:] = data.pd_selected[:] = True
    data.pd_kp[:] = case.kp
    data.pd_kd[:] = case.kd
    data.qfrc_actuator[:] = 91
    for name in schema.HISTORY:
        getattr(data, name)[:] = -7
    action = case.actions[0]
    data = data.replace(qvel=case.qvel, pd_target_length=action.target_length,
                        pd_target_velocity=action.target_velocity, qfrc_applied=action.qfrc_applied)
    return model, transmission.run(model, data), case.actions


def _compare(field, actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    if actual.dtype == np.float64:
        testing.assert_fields({field: actual}, {field: expected}, 'actuation')
    else:
        ratio = np.max(np.abs(actual.astype(float) - expected) / (BOUND * (1 + np.abs(expected.astype(float)))))
        assert ratio <= 1, (field, ratio)


def _balance(data, dt, valid, free_load, force):
    peak = np.zeros(3)
    for env, mask in enumerate(valid):
        if not mask.any():
            continue
        jac = data.actuator_moment[env, mask].astype(float)
        kp = data.pd_kp[env, mask].astype(float)
        kd = data.pd_kd[env, mask].astype(float)
        response = data.mass_response[env].astype(float)
        velocity = jac @ (data.qvel[env] + dt * response @ free_load[env])
        error = data.pd_target_length[env, mask].astype(float) - data.actuator_length[env, mask]
        rhs = kp * (error - dt * velocity) + kd * (data.pd_target_velocity[env, mask] - velocity)
        system = np.eye(len(kp)) + (dt * (kd + dt * kp))[:, None] * (jac @ response @ jac.T)
        solution = force[env, mask].astype(float)
        exact = np.linalg.solve(system, rhs)
        cond = np.linalg.cond(system, np.inf)
        residual = np.abs(system @ solution - rhs) / (BOUND * (abs(system) @ abs(solution) + abs(rhs) + 1))
        forward = abs(solution - exact) / (BOUND * cond * (abs(exact) + 1))
        peak = np.maximum(peak, [cond, residual.max(), forward.max()])
    assert np.all(peak[1:] <= 1), peak


def _reference_check(model, data):
    before = {name: getattr(data, name).copy() for name in (*schema.fields(model), 'qpos')}
    jac = data.actuator_moment
    valid = data.pd_enabled & data.pd_selected
    held = np.where(data.pd_selected, 0, data.actuator_force)
    held_load = (jac.swapaxes(1, 2) @ held[..., None])[..., 0]
    free_load = data.qfrc_applied + held_load
    limited = model.actuator_forcelimited.astype(bool)
    lower, upper = model.actuator_forcerange.T
    _, force, load, _ = transmission_pd.step(
        np.linalg.inv(data.mass_response), jac, data.actuator_length, (jac @ data.qvel[..., None])[..., 0],
        data.pd_target_length, data.pd_target_velocity, data.pd_kp, data.pd_kd, model.opt.timestep,
        np.where(limited, lower, -np.inf), np.where(limited, upper, np.inf), enabled=valid, qfrc_applied=free_load,
    )
    result = implicit_pd_loaded_step.run(model, data)
    _compare('actuator_force', result.actuator_force, force + held)
    _compare('qfrc_actuator', result.qfrc_actuator, load + held_load)
    if data.dtype == np.float32 and not limited.any():
        _balance(data, float(model.opt.timestep), valid, free_load, result.actuator_force)
    np.testing.assert_array_equal(result.pd_valid, valid)
    np.testing.assert_array_equal(result.actuator_force[~valid], held[~valid])
    for name, sample in zip(schema.HISTORY, (data.pd_target_length - data.actuator_length,
                                             data.pd_target_velocity, result.actuator_force), strict=True):
        np.testing.assert_array_equal(getattr(result, name), np.where(valid, sample, before[name]))
    for name, original in before.items():
        np.testing.assert_array_equal(getattr(data, name), original)
        if name not in schema.BINDING.writes:
            assert getattr(result, name) is getattr(data, name)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_first_frame(dtype):
    model, data, _ = _case(dtype)
    loaded = _reference_check(model, data)
    zero = _reference_check(model, data.replace(qfrc_applied=np.zeros_like(data.qfrc_applied)))
    old = implicit_pd_step.run(model, data)
    for name in schema.BINDING.writes:
        np.testing.assert_array_equal(getattr(zero, name), getattr(old, name))
    assert loaded.qfrc_actuator.item() > zero.qfrc_actuator.item()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('response', [.125, .5, 1.25])
def test_signed_sweep(dtype, response):
    model, data, _ = _case(dtype, 129)
    data.mass_response[:] = response
    data.qfrc_applied[:, 0] = np.linspace(-4, 4, data.nenv)
    _reference_check(model, data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disabled_and_held(dtype):
    model, data, _ = _case(dtype, 7)
    data.pd_enabled[::2, 0] = False
    data.pd_enabled[0] = False
    data.pd_selected[1::2, 1] = False
    data.actuator_force[:] = 1.25
    result = _reference_check(model, data)
    np.testing.assert_array_equal(result.qfrc_actuator[0], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_coupled_response(dtype):
    model, base = drive_case(dtype, nv=2, nout=4)
    values = {name: getattr(base, name) for name in (*schema.fields(model), 'qpos') if name != 'qfrc_applied'}
    load = np.zeros_like(base.qvel)
    load[:, 1] = np.arange(base.nenv) - 3
    data = make_data_class((*values, 'qfrc_applied'))(base.nenv, dtype, **values, qfrc_applied=load)
    data.mass_response[:] = [[1, .25], [.25, .5]]
    _reference_check(model, data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_limit_without_refit(dtype):
    model, data, _ = _case(dtype, 7, limited=True)
    result = _reference_check(model, data)
    np.testing.assert_array_equal(result.actuator_force[:, 0], 1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_envelope_uses_actual_speed(dtype):
    model, data, _ = _case(dtype)
    speed = np.array([[0, 1], [0, 1]], dtype=dtype)
    limits = np.array([[1, 0], [1, 0]], dtype=dtype)
    model = replace(model, arrays=dict(model.arrays, pd_speed=speed, pd_drive=limits, pd_brake=limits))
    result = implicit_pd_loaded_step.run(model, data)
    np.testing.assert_array_equal(result.actuator_force, [[.5, -.625]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_two_frames(dtype):
    model, data, actions = _case(dtype, 7)
    first = _reference_check(model, data)
    dt = model.opt.timestep
    velocity = first.qvel + dt * first.mass_response[:, :, 0] * (first.qfrc_actuator + first.qfrc_applied)
    second = first.replace(qpos=first.qpos + dt * velocity, qvel=velocity, qfrc_applied=-first.qfrc_applied,
                           pd_target_length=actions[1].target_length, pd_target_velocity=actions[1].target_velocity)
    _reference_check(model, transmission.run(model, second))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_binding(dtype):
    model, data, _ = _case(dtype)
    assert implicit_pd_loaded_step.BINDING is schema.BINDING
    assert schema.BINDING.segment == 'implicit_pd_loaded_step'
    assert set(schema.BINDING.reads) == set(implicit_pd_step.BINDING.reads) | {'qfrc_applied'}
    assert schema.BINDING.writes == implicit_pd_step.BINDING.writes
    assert schema.fields(model)['qfrc_applied'] == ((model.nv,), model.dtype)
    with pytest.raises(ValueError, match='qfrc_applied'):
        implicit_pd_loaded_step.run(model, data.replace(qfrc_applied=data.qvel[:, 0]))


def _inputs(case):
    if case in ('mixed', 'fixed', 'group', 'global', 'orientation', 'gainless', 'joint'):
        model, base = _fixture(case)
        values = {name: getattr(base, name) for name in (*schema.fields(model), 'qpos') if name != 'qfrc_applied'}
        load = np.zeros_like(base.qvel)
        load[:, 1] = np.arange(base.nenv) - 3
        state = make_data_class((*values, 'qfrc_applied'))(base.nenv, base.dtype, **values, qfrc_applied=load)
        return model, state, ()
    count = 129 if case in RESPONSES else 1 if case == 'first' else 7
    model, state, actions = _case(np.float32, count, limited=case == 'limit')
    if case in RESPONSES:
        state.mass_response[:] = RESPONSES[case]
        state.qfrc_applied[:, 0] = np.linspace(-4, 4, count)
    elif case == 'switch':
        state.pd_enabled[::2, 0] = False
        state.pd_enabled[0] = False
        state.pd_selected[1::2, 1] = False
        state.actuator_force[:] = 1.25
    elif case == 'speed':
        speed = np.array([[0, 1], [0, 1]], np.float32)
        limits = 1 - speed
        model = replace(model, arrays=dict(model.arrays, pd_speed=speed, pd_drive=limits, pd_brake=limits))
    return model, state, actions


def _check(model, state, launch, frame):
    before = {name: getattr(state, name).copy() for name in (*schema.fields(model), 'qpos')}
    expected = implicit_pd_loaded_step.run(model, state)
    actual = launch(state, frame)
    for name, snapshot in before.items():
        np.testing.assert_array_equal(getattr(state, name), snapshot)
        value = getattr(actual, name)
        target = getattr(expected, name)
        assert value.dtype == target.dtype and value.shape == target.shape
        if name not in schema.BINDING.writes or name == 'pd_valid':
            np.testing.assert_array_equal(value, target)
            continue
        if name == 'qfrc_actuator':
            exact = (state.mass_response.diagonal(axis1=1, axis2=2) == 0) | ~expected.pd_valid.any(axis=1)[:, None]
        else:
            exact = ~expected.pd_valid
        np.testing.assert_array_equal(value[exact], target[exact])
        ratio = abs(value.astype(float) - target) / (BOUND * (1 + abs(target.astype(float))))
        assert ratio.max() <= 1, (name, ratio.max())
    if not model.actuator_forcelimited.any() and 'pd_speed' not in model.arrays:
        valid = expected.pd_valid
        held = np.where(valid, 0, expected.actuator_force)
        mobile = state.mass_response.diagonal(axis1=1, axis2=2) > 0
        moment = np.where(mobile[:, None, :] & (valid | (held != 0))[..., None], state.actuator_moment, 0)
        load = state.qfrc_applied + (moment.swapaxes(1, 2) @ held[..., None])[..., 0]
        system = state.replace(actuator_moment=moment)
        if 'pd_orientation' in model.arrays:
            system = system.replace(pd_target_length=expected.pd_last_error,
                                    actuator_length=np.zeros_like(state.actuator_length))
        _balance(system, float(model.opt.timestep), valid, load, actual.actuator_force)
    return actual


def _run(case, root=None):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.pd.implicit_pd_loaded_step import kernel as device

    model, state, actions = _inputs(case)
    group = 2 if case == 'mixed' else 1
    kernel = device.build(model, G=group)
    assert kernel is device.build(model, G=group)
    assert device.BINDING is schema.BINDING
    assert (kernel.segment, kernel.reads, kernel.writes) == (schema.BINDING.segment, schema.BINDING.reads,
                                                           schema.BINDING.writes)
    assert 'qfrc_applied' in kernel.input_names
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY

    def launch(data, frame):
        if root is not None:
            return _compiled(kernel, data, root / str(frame))
        if group != 1:
            return kernel.simulate(data)
        result, info = _conv.run_segment(model, data, schema.BINDING.segment)
        assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label(
            'implicit_pd_loaded_step', 'kernel')
        return result

    for frame in range(2 if case in ('first', 'switch', 'reverse') else 1):
        result = _check(model, state, launch, frame)
        if actions:
            np.testing.assert_array_equal(result.pd_valid, state.pd_selected & state.pd_enabled)
        if case == 'first':
            if frame:
                assert state.qfrc_actuator.item() > result.qfrc_actuator.item()
            state = result.replace(qfrc_applied=np.zeros_like(state.qfrc_applied))
        elif case == 'switch':
            if not frame:
                np.testing.assert_array_equal(result.qfrc_actuator[0], 0)
            state = result.replace(pd_enabled=~state.pd_enabled, qfrc_applied=-state.qfrc_applied)
        elif case == 'reverse' and not frame:
            dt = model.opt.timestep
            velocity = state.qvel + dt * state.mass_response[:, :, 0] * (result.qfrc_actuator + state.qfrc_applied)
            state = transmission.run(model, result.replace(
                qvel=velocity, qpos=state.qpos + dt * velocity, qfrc_applied=-state.qfrc_applied,
                pd_target_length=actions[2].target_length, pd_target_velocity=actions[2].target_velocity))
        elif case == 'limit':
            np.testing.assert_array_equal(result.actuator_force[:, 0], 1)
        elif case == 'speed':
            np.testing.assert_array_equal(result.actuator_force[0], [.5, -.625])


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    _run(case)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, tmp_path):
    _run(case, tmp_path)
