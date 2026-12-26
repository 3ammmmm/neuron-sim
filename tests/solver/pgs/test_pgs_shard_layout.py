"""Explicit row identities and environment-local PGS migration checks."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader, step_extension
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.solver.pgs import pgs_shard_layout, step_pgs
from neuron_sim.solver.pgs.pgs_solve.static import BINDING, EXTENSION, HISTORY
from neuron_sim.solver.pgs.pgs_solve import reference as pgs_solve
from neuron_sim.types import ConstraintType as CT

equal = np.testing.assert_array_equal
WORLD = '''<geom type="plane" size="2 2 1"/>
    <body><joint name="a" type="slide" range="-1 1" frictionloss="1"/><geom size=".2" mass="2"/></body>
    <body pos="1 0 0"><joint name="b" type="slide"/><geom size=".2" mass="2"/></body>'''
EQUALITY = '<equality><joint joint1="a" joint2="b"/></equality>'
KEYS = ((CT.EQUALITY, 0, 0), (CT.FRICTION_DOF, 0, 0), (CT.LIMIT_JOINT, 0, 1), (CT.LIMIT_JOINT, 0, -1))


def scene(count=1, dtype=np.float32, world=WORLD, extra=EQUALITY, warm='enable', extension=EXTENSION):
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>
        <option iterations="0" timestep=".125"><flag warmstart="{warm}"/></option>
        <worldbody>{world}</worldbody>{extra}</mujoco>''')
    model = step_extension.with_extensions(loader.put_model(source), extension)
    snapshot = mujoco.MjData(source)
    mujoco.mj_forward(source, snapshot)
    data = launcher.bind_batch(model, loader.put_data(source, [snapshot] * count, model, dtype))
    return pgs_shard_layout.build(model), data


def seeded(count=1, dtype=np.float32, **options):
    info, data = scene(count, dtype, **options)
    data.pgs_timestep.fill(.25)
    for old, key in enumerate((KEYS[2], KEYS[0], KEYS[3], KEYS[1])):
        data.pgs_type[:, old], data.pgs_id[:, old], data.pgs_direction[:, old] = key
    data.pgs_valid[:] = [True, True, False, True]
    data.pgs_impulse[:] = 10 * np.arange(count)[:, None] + [2, 4, 99, 8]
    data.pgs_contact_id[:] = [1, 0, 2]
    data.pgs_contact_valid[:] = [True, True, False]
    data.pgs_contact_frame[:] = np.eye(3)
    data.pgs_contact_impulse[:] = np.arange(count * 18).reshape(count, 3, 6)
    return info, data


def describe(info, batch):
    return info.describe(batch, mixed_response=np.ones_like(batch.pgs_valid),
                         contact_response=np.ones_like(batch.pgs_contact_valid))


def test_schedule_and_static_shapes():
    info, data = scene(7)
    assert (info.step.kind, info.step.stage, info.step.group) == ('extension', 'acceleration', 'constraints')
    assert info.step.extension.binding == BINDING
    assert set(info.shapes) == set(BINDING.reads + BINDING.writes)
    assert info.mixed_rows == 4 and info.contact_efc_address == (4, 8, 12)
    assert info.shapes['efc_J'] == (16, 2)
    assert info.shapes['pgs_timestep'] == ()
    assert info.shapes['pgs_contact_frame'] == (3, 3, 3)
    with pytest.raises(TypeError):
        info.shapes['pgs_valid'] = (7, 4)
    with pytest.raises(ValueError, match='not enabled'):
        pgs_shard_layout.build(loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>')))
    assert not data.pgs_valid.any()


@pytest.mark.parametrize('count,dtype', [(1, np.float32), (7, np.float64), (129, np.float32)])
def test_round_trip_all_history(count, dtype):
    info, data = seeded(count, dtype)
    order = [*range(count - 1, -1, -2), *range(count - 2, -1, -2)]
    copy = info.select(count, order)
    assert copy.shard.padded == (256 if count == 129 else 128)
    assert list(copy.shard.valid(copy.shard.padded // 128 - 1)) == list(range(count // 128 * 128, count))
    batch = copy.gather(data)
    assert batch.nenv == count
    for name in BINDING.reads:
        actual, original = getattr(batch, name), getattr(data, name)
        assert not np.shares_memory(actual, original)
        equal(actual, original[order], strict=True)
    blank = data.replace(**{name: np.zeros_like(getattr(data, name)) for name in HISTORY})
    result = copy.scatter(batch, blank, history_only=True)
    for name in HISTORY:
        equal(getattr(result, name), getattr(data, name), strict=True)
    equal(blank.pgs_valid, False)
    assert result.qacc is blank.qacc


def test_noncontiguous_selection_and_replacement():
    info, data = seeded(7)
    copy = info.select(7, [5, 0, 3], G=2)
    assert copy.shard.padded == 256
    local = copy.gather(data)
    local.qacc[:, 1] = [7, 8, 9]
    local.qfrc_constraint[:, 0] = [1, 2, 3]
    local.pgs_valid.fill(False)
    local.pgs_contact_valid.fill(False)
    result = copy.scatter(local, data)
    equal(result.qacc[:, 1], [8, *data.qacc[1:3, 1], 9, data.qacc[4, 1], 7, data.qacc[6, 1]])
    equal(result.qfrc_constraint[[5, 0, 3], 0], [1, 2, 3])
    for valid in (result.pgs_valid, result.pgs_contact_valid):
        equal(valid.any(axis=1), [False, True, True, False, True, False, True])
    equal(data.pgs_valid[:, 0], True)


def test_limit_switch_and_expired_history():
    info, data = seeded(2)
    batch = info.select(2, [1, 0]).gather(data)
    batch.efc_active[:, 2:4] = [[True, False], [False, True]]
    batch.efc_J[0, 2] = [1, 0]
    batch.efc_J[1, 3] = [-1, 0]
    frame = describe(info, batch)
    assert frame.mixed_keys == KEYS
    equal(frame.mixed_source, [[1, 3, 0, -1], [1, 3, -1, -1]])
    assert frame.dofs == (((0, 1), (0,), (0,), ()), ((0, 1), (0,), (), (0,)))
    restored = frame.restore(batch)
    equal(restored.pgs_impulse, [[14, 18, 12, 0], [4, 8, 0, 0]])
    equal(restored.pgs_direction, [[0, 0, 1, 0], [0, 0, 0, 0]])
    batch.efc_active[:, 2:4] = [False, True]
    switched = describe(info, batch).restore(batch)
    switched.efc_active[:, 2:4] = [True, False]
    equal(describe(info, switched).mixed_source[:, 2:], -1)


def test_contact_swap_release_and_return():
    info, data = seeded()
    batch = info.select(1, [0]).gather(data)
    frame = describe(info, batch)
    equal(frame.contact_ids, [[0, 1, -1]])
    equal(frame.contact_source, [[1, 0, -1]])
    restored = frame.restore(batch)
    equal(restored.pgs_contact_impulse[0, :2], np.arange(12).reshape(2, 6)[::-1])
    equal(restored.pgs_contact_frame[0, 2], 0)
    restored.efc_active[:, 4:8] = False
    released = describe(info, restored).restore(restored)
    equal(released.pgs_contact_valid, [[False, True, False]])
    equal(released.pgs_contact_impulse[0, 0], 0)
    released.efc_active[:, 4:8] = True
    equal(describe(info, released).contact_source, [[-1, 1, -1]])


def test_no_response_and_duplicate_keys():
    info, data = seeded()
    data.pgs_contact_id[:] = [0, 0, 1]
    data.pgs_contact_valid.fill(True)
    data.pgs_impulse[0, 1] = 0
    frame = info.describe(data, mixed_response=np.array([[True, False, True, True]]),
                          contact_response=np.array([[True, False, True]]))
    equal(frame.mixed_valid, [[True, False, False, False]])
    equal(frame.mixed_source, [[1, -1, -1, -1]])
    equal(frame.contact_source, [[0, -1, -1]])
    assert frame.dofs == (((0, 1), (), (), ()),)
    equal(frame.restore(data).pgs_contact_valid, [[True, False, False]])


def test_disabled_warmstart_keeps_current_activity():
    info, data = seeded(warm='disable')
    frame = describe(info, data)
    equal(frame.mixed_source, -1)
    equal(frame.contact_source, -1)
    equal(frame.mixed_valid, [[True, True, False, False]])
    equal(frame.contact_valid, [[True, True, False]])


def test_zero_rows_and_empty_selection():
    info, data = scene(world='<body><joint/><geom size=".1"/></body>', extra='')
    for ids in ([0], []):
        copy = info.select(1, ids)
        batch = copy.gather(data)
        frame = describe(info, batch)
        assert frame.mixed_source.shape == frame.contact_source.shape == (len(ids), 0)
        result = copy.scatter(frame.restore(batch), data, history_only=True)
        equal(result.pgs_timestep, [0])


def test_formal_zero_round_solve_after_migration():
    info, data = seeded(7)
    copy = info.select(7, [4, 1])
    batch = copy.gather(data)
    batch.efc_active[:, 4:] = False
    batch.efc_J[1, 0] = 0
    batch.efc_frictionloss[:, 1] = 1
    result = copy.scatter(pgs_solve.run(info.model, batch), data)
    equal(result.pgs_valid[[4, 1]], [[True, True, False, False], [False, True, False, False]])
    equal(result.pgs_impulse[[4, 1]], [[22, .125, 0, 0], [0, .125, 0, 0]])
    equal(result.qfrc_constraint[[4, 1]], [[177, -176], [1, 0]])
    equal(result.pgs_contact_valid[[4, 1]], False)
    equal(result.pgs_timestep[[4, 1]], .125)


@pytest.mark.parametrize('ids', [[-1], [1], [0, 0], [False], [0.0]])
def test_invalid_selection(ids):
    info, _ = scene()
    with pytest.raises(ValueError, match='environment ID'):
        info.select(1, ids)


def test_partial_contact_and_bad_response_rejected():
    info, data = seeded()
    with pytest.raises(ValueError, match='response bit'):
        info.describe(data, mixed_response=np.ones((1, 1), bool), contact_response=data.pgs_contact_valid)
    batch = info.select(1, [0]).gather(data)
    batch.efc_active[0, 5] = False
    with pytest.raises(ValueError, match='partial contact'):
        describe(info, batch)


def test_component_object_and_ball_side():
    world = '''<body name="one"><joint type="ball" range="0 45"/><geom size=".1"/></body>
        <body name="two" pos="2 0 0"><joint type="slide"/><geom size=".1"/></body>'''
    extra = '''<equality><weld body1="one"/><connect body1="two" anchor="0 0 0"/></equality>'''
    info, data = scene(world=world, extra=extra)
    keys = ([(CT.EQUALITY, 1, axis) for axis in range(3)] + [(CT.EQUALITY, 0, axis) for axis in range(6)]
            + [(CT.LIMIT_JOINT, 0, -1)])
    batch = info.select(1, [0]).gather(data)
    batch.efc_active[:, :10] = True
    batch.pgs_valid.fill(True)
    for slot, key in enumerate(reversed(keys)):
        batch.pgs_type[0, slot], batch.pgs_id[0, slot], batch.pgs_direction[0, slot] = key
    frame = describe(info, batch)
    assert frame.mixed_keys == tuple(keys)
    equal(frame.mixed_source, [list(reversed(range(10)))])


def test_wrong_shard_or_model_rejected():
    info, data = seeded(2)
    other, target = seeded(2)
    batch = info.select(2, [1, 0]).gather(data)
    with pytest.raises(ValueError, match='order'):
        info.select(2, [0, 1]).scatter(batch, data)
    with pytest.raises(ValueError, match='model'):
        other.select(2, [0]).gather(data)
    with pytest.raises(ValueError, match='model'):
        other.select(2, [1, 0]).scatter(batch, target)


def test_empty_frame_replaces_both_histories():
    info, data = seeded(2)
    copy = info.select(2, [1])
    batch = copy.gather(data)
    batch.efc_active.fill(False)
    result = copy.scatter(pgs_solve.run(info.model, batch), data)
    for name in HISTORY:
        equal(getattr(result, name)[0], getattr(data, name)[0])
        equal(getattr(result, name)[1], .125 if name == 'pgs_timestep' else 0)
    returned = describe(info, copy.gather(result))
    equal(returned.mixed_source, -1)
    equal(returned.contact_source, -1)


def test_new_candidate_in_same_slot_is_cold():
    info, data = seeded()
    batch = info.select(1, [0]).gather(data)
    batch.pgs_contact_id[:] = [0, 1, 2]
    batch.contact_cand[0, 0] = 2
    batch.contact_geom[0, 0] = [1, 2]
    frame = describe(info, batch)
    equal(frame.contact_source, [[-1, 1, -1]])
    equal(frame.restore(batch).pgs_contact_impulse[0, 0], 0)


def test_variant_ports_are_copied_and_its_state_is_history():
    memory = FieldSpec('pgs_test_memory', (2,), 'real', 'solve', 'pgs_test_memory')
    variant = step_pgs._variant((), (memory,), ('qpos',))
    info, data = scene(3, extension=variant)
    assert info.step.extension == variant
    assert set(info.shapes) == set(variant.binding.reads + variant.binding.writes)
    assert info.shapes['pgs_test_memory'] == (2,)
    assert info.history == (*HISTORY, 'pgs_test_memory')
    data = data.replace(pgs_test_memory=np.arange(6, dtype=np.float32).reshape(3, 2))
    copy = info.select(3, [2, 0])
    batch = copy.gather(data)
    equal(batch.pgs_test_memory, data.pgs_test_memory[[2, 0]])
    equal(batch.qpos, data.qpos[[2, 0]])
    blank = data.replace(pgs_test_memory=np.zeros_like(data.pgs_test_memory))
    result = copy.scatter(batch, blank, history_only=True)
    equal(result.pgs_test_memory, [[0, 1], [0, 0], [4, 5]])
