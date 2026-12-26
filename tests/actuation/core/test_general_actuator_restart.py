"""Committed drive history across changes of channel order and control ownership."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.actuation.core.general_actuator_restart import restore_general_actuator, save_general_actuator
from neuron_sim.actuation.core.general_drive_step.static import BINDING, with_chambers
from neuron_sim.types import DisableBit

IDS = [50, 20, 80, 10, 40]
ORDER = [3, 4, 2, 0, 1]
SLOTS = [1, 0, 4, 5, 2, 3]


def _model(order=range(5)):
    drives = [
        '<general joint="x" dyntype="integrator" group="1"/>',
        '<motor joint="x"/>',
        '<motor joint="x" ctrlrange="-1 1"/>',
        '<general joint="x" dyntype="filter" dynprm="0.5" actearly="true"/>',
        '<motor joint="x" group="1"/>',
    ]
    xml = ''.join(drives[index] for index in order)
    model = loader.put_model(mujoco.MjModel.from_xml_string(f'''<mujoco>
        <option timestep="0.125"/><worldbody><body><joint name="x" type="slide"/>
        <geom size="1"/></body></worldbody><actuator>{xml}</actuator></mujoco>'''))
    pairs = [index for index, drive in enumerate(order) if drive in (1, 4)]
    if not pairs:
        return model
    return with_chambers(model, pairs, area=[[1, 1]] * 2, volume0=[[1, 1]] * 2,
                         bulk_modulus=[1, 1], valve_coef=[0, 0], leak_coef=[1, 1],
                         forcerange=[[-20, 20]] * 2, supply_pressure=12, return_pressure=0)


def _step(model, data):
    return launcher.run_segment(model, data, BINDING.segment, device='reference')


def _initial(model, nenv=7, dtype=np.float32):
    data = loader.make_data(model, nenv, dtype)
    data.act[:] = [0.5, -1, 5, 1, 2, 10]
    data.act[:, 0] += np.arange(nenv) / 8
    data.ctrl[:] = [2, -1, 3, 1, 0.5]
    data.actuator_moment[:, :, 0] = [1, -1, 2, 1, -2]
    return data


def _equal(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('reorder', [False, True])
def test_committed_roundtrip_and_switch(dtype, nenv, reorder):
    model = _model()
    original = _initial(model, nenv, dtype)
    live = _step(model, original)
    expected = original.act.copy()
    expected[:, 0] += 0.25
    expected[:, 1:] = [-0.5, 4.5, 1.5, 3, 9]
    _equal(live.act, expected)
    archive = save_general_actuator(model, live, IDS, committed=True)
    order = ORDER if reorder else list(range(5))
    slots = SLOTS if reorder else list(range(6))
    ids = np.array(IDS)[order]
    dest = _model(order)
    target = loader.make_data(dest, nenv, dtype)
    target.actuator_moment[:] = original.actuator_moment[:, order]
    target.act_dot[:] = 16
    target.ctrl[:] = 7
    replay = restore_general_actuator(dest, archive, target, ids, restore_ctrl=True)
    _equal(replay.act, expected[:, slots])
    _equal(replay.ctrl, original.ctrl[:, order])
    _equal(replay.act_dot, np.full_like(replay.act, 16))
    assert save_general_actuator(dest, replay, ids, committed=True) == archive
    commands = ([-1, 0, -2, 0.5, 1], [0, 1, 0, -1, -1], [2, 0, 1, 0, 0])
    for frame, command in enumerate(commands):
        live.ctrl[:] = command
        replay.ctrl[:] = live.ctrl[:, order]
        live = _step(model, live)
        replay = _step(dest, replay)
        if frame == 0:
            rate = np.broadcast_to(np.array([-1, 2, -3, 3, 6, -6], dtype), expected.shape)
            force = np.tile(np.array([0, 2.25, -1, -0.25, -4.5], dtype), (nenv, 1))
            force[:, 0] = expected[:, 0]
            _equal(replay.act, (expected + rate / 8)[:, slots])
            _equal(replay.act_dot, rate[:, slots])
            _equal(replay.actuator_force, force[:, order])
            _equal(replay.qfrc_actuator, force[:, :1] + 4.5)
        _equal(replay.act, live.act[:, slots])
        _equal(replay.act_dot, live.act_dot[:, slots])
        _equal(replay.actuator_force, live.actuator_force[:, order])
        _equal(replay.qfrc_actuator, live.qfrc_actuator)
        _equal(replay.ctrl, live.ctrl[:, order])
        _equal(replay.time, live.time)


@pytest.mark.parametrize('global_pause', [True, False])
def test_pause_then_resume(global_pause):
    model = _model()
    flags = dict(disableflags=DisableBit.ACTUATION) if global_pause else dict(disableactuator=2)
    paused = replace(model, opt=replace(model.opt, **flags))
    first = _step(model, _initial(model))
    held = _step(paused, first)
    _equal(held.act[:, [0, 4, 5]], first.act[:, [0, 4, 5]])
    if global_pause:
        _equal(held.act, first.act)
    else:
        assert np.all(held.act[:, 1] != first.act[:, 1])
    archive = save_general_actuator(paused, held, IDS, committed=True)
    target = _initial(model)
    target.ctrl[:] = -0.5
    restored = restore_general_actuator(model, archive, target, IDS)
    _equal(restored.ctrl, np.full_like(target.ctrl, -0.5))
    live = _step(model, held.replace(ctrl=target.ctrl))
    resumed = _step(model, restored)
    for name in BINDING.writes:
        _equal(getattr(resumed, name), getattr(live, name))


@pytest.mark.parametrize('rows', [[], [6, 0, 3]])
@pytest.mark.parametrize('restore_ctrl', [False, True])
def test_selective_isolated_copy(rows, restore_ctrl):
    model = _model()
    live = _step(model, _initial(model))
    live.ctrl[:, 2] += np.arange(7)
    archive = save_general_actuator(model, live, IDS, committed=True)
    expected = _initial(model)
    expected.ctrl[:] = -1
    expected.act[rows] = live.act[rows]
    if restore_ctrl:
        expected.ctrl[rows] = live.ctrl[rows]
    live.act[:] = live.ctrl[:] = 99
    target = _initial(model)
    target.ctrl[:] = -1
    before = {name: value.copy() for name, value in vars(target).items() if isinstance(value, np.ndarray)}
    restored = restore_general_actuator(model, archive, target, IDS, env_ids=rows, restore_ctrl=restore_ctrl)
    for name, value in before.items():
        _equal(getattr(target, name), value)
        _equal(getattr(restored, name), getattr(expected, name))
    for name in ('act', 'ctrl'):
        assert not np.shares_memory(getattr(restored, name), getattr(target, name))
    live, resumed = _step(model, expected), _step(model, restored)
    for name in BINDING.writes:
        _equal(getattr(resumed, name), getattr(live, name))


@pytest.mark.parametrize('order', [[], [2]])
def test_no_activation(order):
    model = _model(order)
    data = loader.make_data(model, 1, np.float64)
    data.ctrl[:] = 3
    live = _step(model, data)
    archive = save_general_actuator(model, live, order, committed=True)
    target = loader.make_data(model, 1, np.float64)
    restored = restore_general_actuator(model, archive, target, order, restore_ctrl=True)
    _equal(restored.ctrl, data.ctrl)
    assert restored.act.shape == (1, 0)


@pytest.mark.parametrize(('name', 'values'), [
    ('actuator_actadr', [0, 2, -1, 1, 3]),
    ('actuator_actadr', [0, 2, -1, 1, 5]),
    ('actuator_actadr', [0, 2, 0, 1, 4]),
    ('actuator_actnum', [1, 1, 0, 1, 3]),
    ('actuator_ctrladr', [1, 1, 2, 3, 4]),
    ('actuator_dyntype', [2, 7, 0, 1, 7]),
])
def test_reject_interval_or_dynamics_mismatch(name, values):
    model = _model()
    target = _initial(model)
    archive = save_general_actuator(model, target, IDS, committed=True)
    changed = replace(model, arrays={**model.arrays, name: np.array(values)})
    with pytest.raises(ValueError):
        restore_general_actuator(changed, archive, target, IDS)


@pytest.mark.parametrize('ids', [IDS[:-1], [50, 20, 80, 10, 10], [50, 20, 81, 10, 40], [80, 20, 50, 10, 40]])
def test_reject_wrong_channels(ids):
    model = _model()
    data = _initial(model)
    archive = save_general_actuator(model, data, IDS, committed=True)
    with pytest.raises(ValueError):
        restore_general_actuator(model, archive, data, ids)


@pytest.mark.parametrize('rows', [[0, 0], [-1], [7], [False, 1], [1.5], [[1]]])
def test_reject_invalid_rows(rows):
    model = _model()
    data = _initial(model)
    archive = save_general_actuator(model, data, IDS, committed=True)
    with pytest.raises(ValueError):
        restore_general_actuator(model, archive, data, IDS, env_ids=rows)


def test_boundary_and_integrity():
    model = _model()
    data = _initial(model)
    with pytest.raises(ValueError):
        save_general_actuator(model, data, IDS, committed=False)
    archive = save_general_actuator(model, data, IDS, committed=True)
    data.act_dot[:] = np.nan
    data.actuator_force[:] = 42
    assert save_general_actuator(model, data, IDS, committed=True) == archive
    for bad in (archive[:-1], archive[:-1] + bytes([archive[-1] ^ 1])):
        with pytest.raises(ValueError):
            restore_general_actuator(model, bad, data, IDS)
    with pytest.raises(ValueError):
        restore_general_actuator(model, archive, _initial(model, dtype=np.float64), IDS)
    data.act[0, 0] = np.inf
    with pytest.raises(ValueError):
        save_general_actuator(model, data, IDS, committed=True)
