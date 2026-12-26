"""Independent slot and two-frame checks for general drive shard transfers.
"""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.actuation.core import actuation_shard_layout as shards
from neuron_sim.runtime.shard import environment_shards
from neuron_sim.runtime import launcher, loader
from neuron_sim.actuation.core.general_drive_step import static as general_drive_step


def _model(drives):
    return loader.put_model(mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option timestep="0.125"/>
      <worldbody><body><joint name="x" type="slide"/><joint axis="0 1 0"/>
      <geom size="0.5"/></body></worldbody><actuator>{drives}</actuator></mujoco>'''))


@pytest.fixture
def mixed():
    model = _model('''<motor joint="x"/>
        <general joint="x" dyntype="integrator" actearly="true" actrange="-1 1"/>
        <motor joint="x" ctrlrange="-0.5 0.5"/>
        <general joint="x" dyntype="integrator"/>
        <motor joint="x"/>''')
    return general_drive_step.with_chambers(
        model, [4, 0], area=[[1, 1], [1, 1]], volume0=[[4, 4], [4, 4]], bulk_modulus=[4, 4],
        valve_coef=[0, 0], leak_coef=[0.5, 0.5], forcerange=[[-16, 16], [-16, 16]],
        supply_pressure=10, return_pressure=0)


def _plan(model, groups):
    data = loader.make_data(model, sum(map(len, groups)))
    return shards.build(model, environment_shards.build(model, data, groups))


def test_binding_and_versions(mixed):
    plan = _plan(mixed, [[1], [2, 0]])
    assert [tuple(drive.act) for drive in plan.drives] == [(4, 5), (0,), (), (1,), (2, 3)]
    assert [drive.actearly for drive in plan.drives] == [False, True, False, False, False]
    assert {move.field for move in plan.inputs(0)} == set(general_drive_step.BINDING.reads)
    assert {move.field for move in plan.outputs(0)} == set(general_drive_step.BINDING.writes)
    assert all(move.version == 'input' for move in plan.inputs(0))
    assert all(move.version == ('committed' if move.field == 'act' else 'frame') for move in plan.outputs(0))
    for moves in (plan.inputs(0), plan.outputs(0)):
        for field in ('act', 'act_dot'):
            assert [(move.actuator, move.address.global_span, move.address.local_span)
                    for move in moves if move.field == field] == [
                (0, slice(4, 6), slice(10, 12)), (1, slice(0, 1), slice(6, 7)),
                (3, slice(1, 2), slice(7, 8)), (4, slice(2, 4), slice(8, 10))]
    assert [(move.actuator, move.address.local_span) for move in plan.outputs(0)
            if move.field == 'qfrc_actuator'] == [(None, slice(2, 4))]


def test_independent_control_and_force_addresses(mixed):
    arrays = dict(mixed.arrays, actuator_ctrladr=np.array([3, 4, 0, 2, 1]),
                  actuator_outadr=np.array([1, 3, 4, 0, 2]))
    plan = _plan(replace(mixed, arrays=arrays), [[0, 2], [1]])
    assert [move.address.global_span for move in plan.control_updates(2, [4, 0])] == [slice(11, 12), slice(13, 14)]
    assert [move.address.local_span.start for move in plan.outputs(2)
            if move.field == 'actuator_force'] == [6, 8, 9, 5, 7]
    assert [move.address.local_span for move in plan.inputs(2) if move.field == 'actuator_moment'] == [
        slice(12, 14), slice(16, 18), slice(18, 20), slice(10, 12), slice(14, 16)]


def test_sparse_patch_at_batch_boundary(mixed):
    plan = _plan(mixed, [[129], list(reversed(range(129)))])
    data = loader.make_data(mixed, 130, np.float32)
    data.ctrl[0] = [1, 2, 3, 4, 5]
    parts = [loader.make_data(mixed, part.padded, np.float32) for part in plan.placement.shards]
    _copy(plan.control_updates(0, [4, 1]), data, parts)
    expected = np.zeros((256, 5), dtype=np.float32)
    expected[128] = [0, 2, 0, 0, 5]
    np.testing.assert_array_equal(parts[0].ctrl, 0)
    np.testing.assert_array_equal(parts[1].ctrl, expected)
    with pytest.raises(ValueError, match='environment'):
        plan.outputs(130)


def test_incompatible_placement(mixed):
    placement = _plan(_model('<motor joint="x"/>'), [[0]]).placement
    with pytest.raises(ValueError, match='incompatible shard shape'):
        shards.build(mixed, placement)


def _copy(moves, data, parts, *, reverse=False):
    for move in moves:
        address = move.address
        whole = getattr(data, move.field).reshape(-1)[address.global_span]
        local = getattr(parts[address.shard], move.field).reshape(-1)[address.local_span]
        if reverse:
            whole[:] = local
        else:
            local[:] = whole


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 259])
def test_two_frames(mixed, dtype, nenv):
    data = loader.make_data(mixed, nenv, dtype)
    data.ctrl[:] = [2, 1, -3, -0.5, 4]
    data.act[:] = [0.9375, -1, 5, 2, 3, 7]
    data.act[:, 1] += np.arange(nenv) / 64
    data.act_dot[:] = -99
    data.actuator_moment[:, :, 0] = 1
    for frame in range(2):
        ids = np.arange(nenv)[::-1] if not frame else np.roll(np.arange(nenv), 3)
        groups = [ids[::2], ids[1::2]]
        placement = environment_shards.build(mixed, data, groups)
        plan = shards.build(mixed, placement)
        parts = [loader.make_data(mixed, part.nenv, dtype) for part in placement.shards]
        for env in range(nenv):
            _copy(plan.inputs(env), data, parts)
        selected = int(ids[-1])
        data.ctrl[selected, [3, 1]] = [frame + 1, -2]
        _copy(plan.control_updates(selected, [3, 1]), data, parts)
        raw = data.ctrl.copy()
        old = data.act.copy()
        for core, group in enumerate(groups):
            for field in general_drive_step.BINDING.reads:
                np.testing.assert_array_equal(getattr(parts[core], field), getattr(data, field)[group])
        results = [launcher.run_segment(mixed, part, 'general_drive_step', device='reference') if part.nenv else part
                   for part in parts]
        for core in reversed(range(len(groups))):
            for env in groups[core][::-1]:
                _copy(plan.outputs(env), data, results, reverse=True)
        rate = np.empty_like(old)
        rate[:, :2] = raw[:, [1, 3]]
        for start in (2, 4):
            rate[:, start] = (old[:, start + 1] - old[:, start]) / 2
            rate[:, start + 1] = -rate[:, start]
        committed = old + rate / 8
        committed[:, 0] = np.clip(committed[:, 0], -1, 1)
        force = np.column_stack((committed[:, 4] - committed[:, 5], committed[:, 0],
                                 np.clip(raw[:, 2], -0.5, 0.5), old[:, 1], committed[:, 2] - committed[:, 3]))
        np.testing.assert_array_equal(data.ctrl, raw)
        np.testing.assert_array_equal(data.act_dot, rate)
        np.testing.assert_array_equal(data.act, committed)
        np.testing.assert_array_equal(data.actuator_force, force)
        np.testing.assert_array_equal(data.qfrc_actuator[:, 0], force.sum(axis=1))
        np.testing.assert_array_equal(data.qfrc_actuator[:, 1], 0)


@pytest.mark.parametrize('drives', ['', '<motor joint="x"/>'])
def test_no_history(drives):
    plan = _plan(_model(drives), [[], [0]])
    assert not any(move.field in ('act', 'act_dot') for move in plan.inputs(0) + plan.outputs(0))
    assert len(plan.control_updates(0, range(len(plan.drives)))) == len(plan.drives)


@pytest.mark.parametrize(('field', 'index', 'value'), [
    ('actadr', 4, 1), ('actadr', 2, 0), ('actnum', 0, 3), ('actnum', 4, 1),
    ('ctrladr', 1, 0), ('outadr', 2, -1)])
def test_invalid_block(mixed, field, index, value):
    name = 'actuator_' + field
    values = getattr(mixed, name).copy()
    values[index] = value
    with pytest.raises(ValueError, match=field[:-3]):
        _plan(replace(mixed, arrays={**mixed.arrays, name: values}), [[0]])


@pytest.mark.parametrize('ids', [[1, 1], [-1], [5], [True]])
def test_reject_bad_patch(mixed, ids):
    plan = _plan(mixed, [[0]])
    with pytest.raises(ValueError, match='actuator'):
        plan.control_updates(0, ids)
