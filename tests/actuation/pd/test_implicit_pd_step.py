"""Independent end-velocity/force system for the shared PD segment, then the kernel against the reference.

Both device levels use the same current-frame drive inputs and write set.
"""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.actuation.pd.implicit_pd_step import static as schema
from neuron_sim.actuation.pd.implicit_pd_step import reference as implicit_pd_step
from neuron_sim.actuation.core.transmission import reference as transmission
from neuron_sim.types import DisableBit, make_data_class
from tests.support import fixtures as testing

CASES = ('transmission', 'mixed', 'held', 'fixed', 'tail', 'orientation', 'envelope', 'group',
         'global', 'gainless', 'joint', 'empty_drives')
BOUND = 16 * np.finfo(np.float32).eps


def _case(dtype, nenv=7, nv=2, nout=3, **arrays):
    bodies = ''.join(f'<body><joint name="j{index}"/><geom size=".1"/></body>' for index in range(nv))
    motors = ''.join(f'<motor joint="j{index % nv}" gear="{index - 2.5}" group="{index}"/>'
                     for index in range(nout))
    xml = (f'<mujoco><option timestep=".125"/><worldbody>{bodies}</worldbody>'
           f'<actuator>{motors}</actuator></mujoco>')
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    model = replace(model, arrays={**model.arrays, **arrays}).cast(dtype)
    ports = schema.fields(model)
    data = make_data_class((*ports, 'qpos'))(nenv, dtype, **{
        name: np.zeros((nenv, *shape), kind) for name, (shape, kind) in ports.items()
    }, qpos=np.zeros((nenv, nv), dtype))
    rng = np.random.default_rng(904)
    for name in ('qvel', 'qpos', 'actuator_length', 'actuator_moment', 'pd_target_length', 'pd_target_velocity',
                 'actuator_force', *schema.HISTORY):
        value = getattr(data, name)
        value[:] = rng.uniform(-1, 1, value.shape)
    factor = rng.uniform(-.5, .5, (nenv, nv, nv))
    data.mass_response[:] = np.eye(nv) + factor @ factor.swapaxes(1, 2)
    data.pd_enabled[:] = data.pd_selected[:] = True
    data.pd_kp[:] = rng.uniform(.5, 3, (nenv, nout))
    data.pd_kd[:] = rng.uniform(.1, 1, (nenv, nout))
    data.qfrc_actuator[:] = 91
    return model, data


def _compare(actual, expected, field):
    assert actual.shape == expected.shape
    if actual.dtype == np.float64:
        segment = 'integrate_euler' if field == 'qpos' else 'actuation'
        testing.assert_fields({field: actual}, {field: expected}, segment)
    else:
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(expected))
        ratio = np.max(np.abs(actual.astype(float) - expected) / bound, initial=0)
        assert ratio <= 1, (field, ratio)


def _check(model, data, rotation=None):
    before = {name: getattr(data, name).copy() for name in schema.fields(model)}
    error = data.pd_target_length.astype(float) - data.actuator_length
    if rotation is not None:
        error[:, [2, 0, 3]] = rotation
    dt = float(model.opt.timestep)
    forces, loads, masks = [], [], []
    for row in range(data.nenv):
        mass = data.mass_response[row].astype(float)
        jac = data.actuator_moment[row].astype(float)
        jac[:, mass.diagonal() == 0] = 0
        spring = data.pd_kp[row].astype(float)
        damping = data.pd_kd[row].astype(float)
        valid = (data.pd_enabled[row] & data.pd_selected[row] & ((spring + damping) > 0)
                 & ((jac @ mass @ jac.T).diagonal() > 0))
        system = np.block([[np.eye(model.nv), -dt * mass @ jac.T],
                           [np.diag(valid * (dt * spring + damping)) @ jac, np.eye(model.nout)]])
        request = spring * error[row] + damping * data.pd_target_velocity[row]
        rhs = np.where(data.pd_selected[row], valid * request, data.actuator_force[row])
        force = np.linalg.solve(system, np.r_[data.qvel[row], rhs])[model.nv:]
        forces.append(force)
        loads.append(jac.T @ force)
        masks.append(valid)
    result = implicit_pd_step.run(model, data)
    valid = np.stack(masks)
    np.testing.assert_array_equal(result.pd_valid, valid)
    _compare(result.actuator_force, np.stack(forces), 'actuator_force')
    _compare(result.qfrc_actuator, np.stack(loads), 'qfrc_actuator')
    np.testing.assert_array_equal(result.actuator_force[data.pd_selected & ~valid], 0)
    np.testing.assert_array_equal(result.actuator_force[~data.pd_selected], data.actuator_force[~data.pd_selected])
    _compare(result.pd_last_error, np.where(valid, error, before['pd_last_error']), 'qpos')
    np.testing.assert_array_equal(result.pd_last_error[~valid], before['pd_last_error'][~valid])
    np.testing.assert_array_equal(result.pd_last_target_velocity,
                                  np.where(valid, data.pd_target_velocity, before['pd_last_target_velocity']))
    np.testing.assert_array_equal(result.pd_last_force, np.where(valid, result.actuator_force, before['pd_last_force']))
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(data, name), value)
        if name not in schema.BINDING.writes:
            assert getattr(result, name) is getattr(data, name)
    assert result.qpos is data.qpos
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize('nenv,nv,nout', [(1, 1, 1), (7, 3, 2), (129, 2, 5)])
def test_dense(dtype, nenv, nv, nout):
    model, data = _case(dtype, nenv, nv, nout)
    assert implicit_pd_step.BINDING is schema.BINDING
    assert schema.BINDING.segment == 'implicit_pd_step'
    assert set(schema.BINDING.writes) == {'actuator_force', 'qfrc_actuator', 'pd_valid', 'pd_last_error',
                                         'pd_last_target_velocity', 'pd_last_force'}
    result = _check(model, data)
    assert result.actuator_force.dtype == result.qfrc_actuator.dtype == dtype


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_current_transmission(dtype):
    model, data = _case(dtype, nv=1, nout=1)
    for sign in (1, -1):
        data = transmission.run(model, data.replace(qpos=sign * np.ones_like(data.qpos)))
        gear = -2.5
        length = gear * sign
        speed = gear * data.qvel.astype(float)
        kp, kd = data.pd_kp.astype(float), data.pd_kd.astype(float)
        numerator = kp * (data.pd_target_length.astype(float) - length - .125 * speed)
        numerator += kd * (data.pd_target_velocity - speed)
        force = numerator / (1 + .125 * (kd + .125 * kp) * gear**2 * data.mass_response[:, 0].astype(float))
        data = implicit_pd_step.run(model, data)
        _compare(data.actuator_force, force, 'actuator_force')
        _compare(data.qfrc_actuator, gear * force, 'qfrc_actuator')


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mixed_frames(dtype):
    model, data = _case(dtype, 129, 3, 4)
    data.mass_response[::2, 1, :] = data.mass_response[::2, :, 1] = 0
    data.actuator_moment[::2, 1] = [0, 1, 0]
    data.pd_kp[::3, 0] = data.pd_kd[::3, 0] = 0
    data.pd_enabled[1::3, 2] = False
    data.pd_kd[:, 3] = data.pd_kp[:, 2] = 0
    for frame in range(4):
        selected = (np.arange(129)[:, None] + np.arange(4) + frame) % 5 != 0
        data = _check(model, data.replace(pd_selected=selected, pd_target_length=-data.pd_target_length,
                                         pd_target_velocity=data.pd_target_velocity + dtype(.25)))
        np.testing.assert_array_equal(data.qfrc_actuator[::2, 1], 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_world_orientation(dtype):
    model, data = _case(dtype, nv=3, nout=4, pd_orientation=np.array([[2, 0, 3]]))
    data.pd_xquat[:, 0] = [0, 1, 0, 0]
    data.pd_target_xquat[:, 0] = [0, 0, 1, 0]
    data.pd_target_xquat[::2] *= -1
    data.pd_target_length[:, [2, 0, 3]] = 77
    data = _check(model, data, [0, 0, np.pi])
    data.pd_target_xquat[:, 0] = [0, .5**.5, .5**.5, 0]
    data = _check(model, data, [0, 0, np.pi / 2])
    _check(model, data.replace(pd_target_xquat=-data.pd_xquat), [0, 0, 0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_limits_and_speed(dtype):
    model, data = _case(dtype, nv=1, nout=1, pd_speed=np.array([[0., 2.]]), pd_drive=np.array([[2., 0.]]),
                        pd_brake=np.array([[1., .5]]), actuator_forcelimited=np.array([True]),
                        actuator_forcerange=np.array([[-1.25, 1.25]]), jnt_actfrclimited=np.array([True]),
                        jnt_actfrcrange=np.array([[-2.25, 2.25]]))
    data.actuator_moment[:] = -2
    data.pd_target_length[:] = 100
    for sign in (1, -1):
        data.qvel[:, 0] = sign * np.array([0, -.5, -1, -2, .5, 1, 2])
        data = implicit_pd_step.run(model, data)
        expected = np.array([1.25, 1, 0, 0, .75, .5, .5] if sign == 1 else [1.25, .75, .5, .5, 1, 0, 0])
        np.testing.assert_array_equal(data.actuator_force[:, 0], expected)
        np.testing.assert_array_equal(data.pd_last_force[:, 0], expected)
        np.testing.assert_array_equal(data.qfrc_actuator[:, 0], np.maximum(-2.25, -2 * expected))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_disabled(dtype):
    model, data = _case(dtype)
    model = replace(model, opt=replace(model.opt, disableactuator=2))
    data.actuator_moment[:, 1] = np.nan
    result = implicit_pd_step.run(model, data)
    assert np.isfinite(result.qfrc_actuator).all()
    np.testing.assert_array_equal(result.actuator_force[:, 1], 0)
    np.testing.assert_array_equal(result.pd_last_force[:, 1], data.pd_last_force[:, 1])
    model = replace(model, opt=replace(model.opt, disableflags=DisableBit.ACTUATION))
    result = implicit_pd_step.run(model, data)
    for name in schema.HISTORY:
        np.testing.assert_array_equal(getattr(result, name), getattr(data, name))
    for name in ('pd_valid', 'actuator_force', 'qfrc_actuator'):
        np.testing.assert_array_equal(getattr(result, name), 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_wrong_identity(dtype):
    model, data = _case(dtype)
    with pytest.raises(ValueError, match='actuator_moment'):
        implicit_pd_step.run(model, data.replace(actuator_moment=data.actuator_moment.swapaxes(1, 2)))
    with pytest.raises(ValueError, match='pd_target_velocity'):
        implicit_pd_step.run(model, data.replace(pd_target_velocity=data.pd_target_velocity[:, :1]))
    with pytest.raises(ValueError, match='pd_orientation'):
        _case(dtype, pd_orientation=np.array([[1, 1, 2]]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize('nenv,nout', [(0, 1), (7, 0)])
def test_empty(dtype, nenv, nout):
    model, data = _case(dtype, nenv, 1, nout)
    result = implicit_pd_step.run(model, data)
    assert result.actuator_force.shape == (nenv, nout)
    assert result.qfrc_actuator.shape == (nenv, 1)
    np.testing.assert_array_equal(result.qfrc_actuator, 0)


def _fixture(case):
    if case == 'transmission':
        model, state = _case(np.float32, nenv=1, nv=1, nout=1)
        return model, transmission.run(model, state)
    if case == 'orientation':
        model, state = _case(np.float32, nv=3, nout=4, pd_orientation=np.array([[2, 0, 3]]))
        state.pd_xquat[:, 0] = [0, 1, 0, 0]
        state.pd_target_xquat[:, 0] = [0, 0, 1, 0]
        state.pd_target_xquat[1::2, 0] = [0, .5**.5, .5**.5, 0]
        state.pd_target_xquat[::3] *= -1
        state.pd_target_length[:, [2, 0, 3]] = 77
        return model, state
    if case == 'envelope':
        model, state = _case(np.float32, nv=1, nout=1, pd_speed=np.array([[0., 1., 2.]]),
                             pd_drive=np.array([[2., 1., 0.]]), pd_brake=np.array([[1., .75, .5]]),
                             actuator_forcelimited=np.array([True]), actuator_forcerange=np.array([[-1.25, 1.25]]),
                             jnt_actfrclimited=np.array([True]), jnt_actfrcrange=np.array([[-2.25, 2.25]]))
        state.actuator_moment[:] = -2
        state.pd_target_length[:] = 100
        state.qvel[:, 0] = [0, -.5, -1, -2, .25, .75, 2]
        return model, state
    if case == 'empty_drives':
        return _case(np.float32, nout=0)
    model, state = _case(np.float32, nenv=129 if case == 'tail' else 7)
    if case == 'mixed':
        state.pd_selected[::2, 2] = False
        state.pd_enabled[::2, 0] = False
        state.pd_kd[1::2, 1] = 0
        state.pd_kp[::3, 2] = 0
    elif case == 'held':
        state.pd_selected[:, 1] = False
        state.actuator_force[:, 1] = np.arange(7) - 3
        state.actuator_moment[3, 1] = np.nan
    elif case == 'fixed':
        state.mass_response[::2, 0, :] = state.mass_response[::2, :, 0] = 0
        state.mass_response[1] = 0
        state.actuator_moment[::2, :, 0] = np.nan
    elif case == 'tail':
        state.pd_selected[::5, 1] = False
        state.pd_enabled[::3, 2] = False
        state.pd_target_velocity[-1] = [-2, 1, 3]
    elif case == 'group':
        model = replace(model, opt=replace(model.opt, disableactuator=2))
        state.actuator_moment[:, 1] = np.nan
        state.pd_selected[::2, 1] = False
    elif case == 'global':
        model = replace(model, opt=replace(model.opt, disableflags=DisableBit.ACTUATION))
        state.pd_selected[:] = False
    elif case == 'gainless':
        state.pd_kp[::2] = state.pd_kd[::2] = 0
        state.actuator_moment[1::2, 0] = 0
    elif case == 'joint':
        model = replace(model, arrays={**model.arrays, 'jnt_actfrclimited': np.ones(2, bool),
                                      'jnt_actfrcrange': np.array([[.25, .5], [-.3, .2]], np.float32)})
        state.actuator_moment[::2, :, 0] = 0
        state.pd_selected[1::2, 1] = False
    return model, state


def _compiled(kernel, state, root):
    from tests.support import compiled

    chunks = {name: [] for name in kernel.output_names}
    for batch, args in enumerate(kernel.batches(state)):
        folder = root / str(batch)
        folder.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(chunks, outputs, strict=True):
            host = getattr(state, name)
            assert tile.shape == (128, kernel.G, *host.shape[1:])
            assert tile.dtype == (np.int32 if host.dtype == bool else np.float32)
            if host.dtype == bool:
                assert np.isin(tile, [0, 1]).all()
            chunks[name].append(tile.reshape(-1, *host.shape[1:]).astype(host.dtype))
    return state.replace(**{name: np.concatenate(parts)[:state.nenv] for name, parts in chunks.items()})


def _residual(model, state, result, reference):
    dt = float(model.opt.timestep)
    peak = 0.
    condition = 1.
    for row, valid in enumerate(reference.pd_valid):
        if not valid.any():
            continue
        mass = state.mass_response[row].astype(float)
        moment = np.where((mass.diagonal() > 0) & np.isfinite(state.actuator_moment[row]),
                          state.actuator_moment[row], 0).astype(float)
        jac = moment[valid]
        held = np.where(valid, 0, reference.actuator_force[row])
        speed = jac @ (state.qvel[row] + dt * mass @ moment.T @ held)
        spring = state.pd_kp[row, valid].astype(float)
        damping = state.pd_kd[row, valid].astype(float)
        rhs = spring * (reference.pd_last_error[row, valid] - dt * speed)
        rhs += damping * (state.pd_target_velocity[row, valid] - speed)
        matrix = np.eye(valid.sum()) + (dt * (damping + dt * spring))[:, None] * (jac @ mass @ jac.T)
        condition = max(condition, np.linalg.cond(matrix, np.inf))
        force = result.actuator_force[row, valid].astype(float)
        bound = BOUND * (abs(matrix) @ abs(force) + abs(rhs) + 1)
        peak = max(peak, np.max(abs(matrix @ force - rhs) / bound))
    assert condition <= 64 and peak <= 1


def _run(case, launch):
    from neuron_sim.actuation.pd.implicit_pd_step import kernel as device

    model, state = _fixture(case)
    group = 2 if case == 'mixed' else 1
    kernel = device.build(model, G=group)
    assert kernel is device.build(model, G=group)
    assert device.BINDING is schema.BINDING
    assert (kernel.reads, kernel.writes) == (schema.BINDING.reads, schema.BINDING.writes)
    for frame in range(2 if case in ('transmission', 'mixed', 'orientation', 'tail') else 1):
        if frame and case == 'tail':
            target = state.pd_target_length.copy()
            target[-1, 0] += 1
            state = state.replace(pd_target_length=target)
        elif frame:
            state = state.replace(pd_target_length=-state.pd_target_length,
                                  pd_target_velocity=state.pd_target_velocity + np.float32(.75),
                                  qvel=-state.qvel, mass_response=state.mass_response * 2,
                                  pd_target_xquat=-state.pd_xquat, pd_selected=np.roll(state.pd_selected, 1, axis=0))
            if case == 'transmission':
                state = transmission.run(model, state.replace(qpos=-state.qpos))
        before = {name: getattr(state, name).copy() for name in (*schema.fields(model), 'qpos')}
        expected = implicit_pd_step.run(model, state)
        actual = launch(kernel, state, frame)
        for name, snapshot in before.items():
            np.testing.assert_array_equal(getattr(state, name), snapshot)
            value = getattr(actual, name)
            target = getattr(expected, name)
            assert value.dtype == target.dtype and value.shape == target.shape
            if name not in kernel.writes or name == 'pd_valid':
                np.testing.assert_array_equal(value, target)
                continue
            exact = (state.mass_response.diagonal(axis1=1, axis2=2) == 0 if name == 'qfrc_actuator'
                     else ~expected.pd_valid)
            np.testing.assert_array_equal(value[exact], target[exact])
            ratio = np.max(abs(value.astype(float) - target) / (BOUND * (1 + abs(target))), initial=0)
            assert ratio <= 1, (name, ratio)
        if case != 'envelope':
            _residual(model, state, actual, expected)
        if case == 'transmission':
            np.testing.assert_array_equal(state.actuator_moment, [[[-2.5]]])
            np.testing.assert_array_equal(actual.qfrc_actuator, -2.5 * actual.actuator_force)
        if frame and case == 'tail':
            for name in kernel.writes:
                np.testing.assert_array_equal(getattr(actual, name)[:-1], before[name][:-1])
            assert actual.actuator_force[-1, 0] != before['actuator_force'][-1, 0]
        state = actual


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    _run(case, lambda kernel, state, frame: kernel.simulate(state))


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, tmp_path):
    _run(case, lambda kernel, state, frame: _compiled(kernel, state, tmp_path / str(frame)))


def test_called_by_name_on_every_device():
    from neuron_sim import ops

    operator = ops.get('implicit_pd_step')
    assert operator.invocation == 'entry' and operator.device_entry == 'run'
    assert operator.devices == ('reference', 'sim', 'trn')
    model, state = _fixture('mixed')
    result = ops.run('implicit_pd_step', model, state)
    for name in schema.BINDING.writes:
        np.testing.assert_array_equal(getattr(result, name), getattr(implicit_pd_step.run(model, state), name))


@pytest.mark.simulator
@pytest.mark.parametrize('case', ('mixed', 'orientation', 'tail'))
def test_by_name_in_the_simulator(case):
    from neuron_sim import ops
    from neuron_sim.actuation.pd.implicit_pd_step import kernel as device

    model, state = _fixture(case)
    expected = device.build(model).simulate(state)
    actual = ops.run('implicit_pd_step', model, state, device='simulator')
    for name in schema.BINDING.writes:
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    assert actual.qpos is state.qpos


@pytest.mark.simulator
def test_by_name_on_a_device_refuses_an_incomplete_batch():
    from neuron_sim import ops

    model, state = _case(np.float32)
    ports = {name: getattr(state, name) for name in schema.fields(model) if name != 'pd_target_length'}
    partial = make_data_class((*ports, 'qpos'))(state.nenv, np.float32, **ports, qpos=state.qpos)
    with pytest.raises(ValueError, match='pd_target_length'):
        ops.run('implicit_pd_step', model, partial, device='simulator')
    model, state = _case(np.float64)
    with pytest.raises(TypeError, match='float32'):
        ops.run('implicit_pd_step', model, state, device='simulator')


@pytest.mark.chip
@pytest.mark.parametrize('case', ('transmission', 'mixed', 'orientation', 'envelope', 'tail'))
def test_by_name_on_trainium(case):
    """The documented call with a host batch reaches the device and matches the reference."""
    from neuron_sim import ops

    model, _ = _fixture(case)
    _run(case, lambda kernel, state, frame: ops.run('implicit_pd_step', model, state, device='trainium'))
