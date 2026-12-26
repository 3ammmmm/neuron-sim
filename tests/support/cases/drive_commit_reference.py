"""Euler commit reference for the general drive step. No launcher or NumPy reference results enter the equations."""

from dataclasses import dataclass

import mujoco
import numpy as np

from tests.support import fixtures as testing

STATE = ('act', 'act_dot', 'qpos', 'qvel', 'time')
FORCES = ('actuator_force', 'qfrc_actuator')


@dataclass(frozen=True)
class Call:
    xml: str
    ctrl: np.ndarray
    operation: str
    drive: str = 'actuation'
    disabled: str = 'none'

    def model(self):
        """C surrogate: the rail motor accepts the computed chamber thrust directly."""
        if self.operation not in ('forward', 'step') or self.drive not in ('actuation', 'general_drive_step', 'mixed'):
            raise ValueError('unknown operation or drive')
        model = mujoco.MjModel.from_xml_string(self.xml)
        if self.drive == 'mixed':
            model.actuator_gainprm[2, 0] = 1
        if self.disabled == 'global':
            model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
        elif self.disabled == 'group':
            model.actuator_group[[1, 2]] = 2
            model.opt.disableactuator = 1 << 2
        elif self.disabled != 'none':
            raise ValueError('unknown disable mode')
        return model


def initial(schedule, *, mixed=False):
    """Detached public history; seed nonzero rates to expose disabled-path writes."""
    state = {name: value.copy() for name, value in schedule.initial.items()}
    if mixed:
        pressure = state['qpos'] + [3., 5.]
        state['act'] = np.column_stack((state['act'], pressure)).astype(schedule.ctrl.dtype)
    state['act_dot'] = np.full_like(state['act'], 7)
    state['time'] = np.zeros(len(state['act']), dtype=schedule.ctrl.dtype)
    return state


def _chamber(pressure, command, length, speed, timestep):
    """One explicit fluid step: areas 2/1, volumes 8/4, bulk 8, ports 9/1."""
    left, right = pressure
    opening = np.clip(command, -1, 1)
    leak = (left - right) / 8
    if opening >= 0:
        flow_left = opening * np.sqrt(max(9 - left, 0))
        flow_right = -opening * np.sqrt(max(right - 1, 0))
    else:
        flow_left = opening * np.sqrt(max(left - 1, 0))
        flow_right = -opening * np.sqrt(max(9 - right, 0))
    left += timestep * 8 * (flow_left - leak - 2 * speed) / (8 + 2 * length)
    right += timestep * 8 * (flow_right + leak + speed) / (4 - length)
    return np.array([left, right]), np.clip(2 * left - right, -8, 8)


def reference(call, before):
    """Compute one event from the actual entrance, including the raw drive boundary."""
    model = call.model()
    mixed = call.drive == 'mixed'
    old = before['act'].astype(float)
    if old.shape != (len(call.ctrl), model.na + 2 * mixed) or before['act_dot'].shape != old.shape:
        raise ValueError('history does not match the drive layout')
    advanced = old.copy()
    rate = before['act_dot'].astype(float)
    states = []
    for index, ctrl in enumerate(call.ctrl):
        data = mujoco.MjData(model)
        data.qpos[:], data.qvel[:] = before['qpos'][index], before['qvel'][index]
        data.time = before['time'][index]
        data.act[:], data.act_dot[:] = old[index, :model.na], rate[index, :model.na]
        data.ctrl[:] = ctrl
        mujoco.mj_step1(model, data)
        if mixed and call.disabled != 'global':
            if call.disabled == 'none':
                advanced[index, -2:], data.ctrl[2] = _chamber(
                    old[index, -2:], float(ctrl[2]), data.actuator_length[2], data.actuator_velocity[2],
                    model.opt.timestep)
            rate[index, -2:] = (advanced[index, -2:] - old[index, -2:]) / model.opt.timestep
        mujoco.mj_step2(model, data)
        advanced[index, :model.na] = data.act
        rate[index, :model.na] = data.act_dot
        states.append(data)
    step = call.operation == 'step'
    result = {name: np.stack([getattr(data, name) for data in states]) for name in (*FORCES, 'qacc')}
    for name in ('qpos', 'qvel', 'time'):
        result[name] = np.stack([getattr(data, name) for data in states]) if step else before[name].copy()
    return dict(result, consumed=old, act_dot=rate, ctrl=call.ctrl.copy(),
                drive_act=(old if call.drive == 'actuation' else advanced).copy(),
                act=(advanced if step else old).copy())


def _check_drive(call, before, actual, expected):
    dtype = call.ctrl.dtype
    for name, value in [('consumed', before['act']), ('ctrl', call.ctrl)]:
        np.testing.assert_array_equal(actual[name], value, strict=True, err_msg=name)
    if call.drive == 'actuation' or call.disabled == 'global':
        np.testing.assert_array_equal(actual['drive_act'], before['act'], strict=True, err_msg='drive_act')
    if call.disabled == 'global':
        np.testing.assert_array_equal(actual['act_dot'], before['act_dot'], strict=True, err_msg='act_dot')
        for name in FORCES:
            np.testing.assert_array_equal(actual[name], 0, err_msg=name)
    if call.disabled == 'group':
        held = [0, 2, 3] if call.drive == 'mixed' else [0]
        np.testing.assert_array_equal(actual['drive_act'][:, held], before['act'][:, held])
        np.testing.assert_array_equal(actual['actuator_force'][:, [1, 2]], 0)
        if call.drive == 'mixed':
            np.testing.assert_array_equal(actual['act_dot'][:, -2:], 0)
    if call.drive == 'actuation':
        names = ('act_dot', *FORCES)
        testing.assert_fields(actual, {name: expected[name] for name in names}, 'actuation', dtype=dtype)
        return
    for name in ('drive_act', 'act_dot', *FORCES):
        value, target = actual[name], expected[name]
        assert value.shape == target.shape and value.dtype == dtype, name
        scale = np.abs(target)
        if name == 'act_dot' and call.drive == 'mixed':
            pressure_scale = np.abs(expected['drive_act'][:, -2:]) + np.abs(expected['consumed'][:, -2:])
            scale[:, -2:] = pressure_scale / call.model().opt.timestep
        bound = 16 * np.finfo(dtype).eps * (scale + 1)
        ratio = np.max(np.abs(value.astype(float) - target) / bound)
        assert ratio <= 1, f'{name}: error/bound {ratio}'


def check_probe(call, before, probe):
    """Check only segment outputs, never a public commit."""
    expected = reference(call, before)
    _check_drive(call, before, probe, expected)
    return expected


def check_events(calls, start, events):
    """Require full public snapshots and replay each call from the prior publication."""
    before = start
    for index, (call, actual) in enumerate(zip(calls, events, strict=True)):
        assert all(name in actual for name in (*STATE, 'qacc')), f'event {index}: missing public snapshot'
        expected = reference(call, before)
        _check_drive(call, before, actual, expected)
        testing.assert_fields(actual, {'qacc': expected['qacc']}, 'forward', dtype=call.ctrl.dtype)
        if call.operation == 'forward' or call.disabled == 'global':
            np.testing.assert_array_equal(actual['act'], before['act'], strict=True, err_msg='act')
        elif call.drive != 'actuation':
            np.testing.assert_array_equal(actual['act'], actual['drive_act'], strict=True, err_msg='act')
        elif call.disabled == 'group':
            np.testing.assert_array_equal(actual['act'][:, 0], before['act'][:, 0], err_msg='act')
        if call.operation == 'forward':
            for name in ('time', 'qpos', 'qvel'):
                np.testing.assert_array_equal(actual[name], before[name], strict=True, err_msg=name)
        else:
            names = ('qpos', 'qvel', 'time', 'act')
            testing.assert_fields(actual, {name: expected[name] for name in names}, 'integrate_euler',
                                  dtype=call.ctrl.dtype)
        before = actual
