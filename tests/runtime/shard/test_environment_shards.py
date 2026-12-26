"""Independent row enumeration and C-order address checks for host sharding."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.shard import environment_shards
from neuron_sim.runtime import loader


@pytest.fixture(scope='module')
def model():
    source = mujoco.MjModel.from_xml_string('''
    <mujoco>
      <worldbody>
        <geom type="plane" size="1 1 .1"/>
        <geom type="plane" size="1 1 .1" pos="0 0 -.1"/>
        <geom type="plane" size="1 1 .1" pos="0 0 -.2"/>
        <body name="ball"><freejoint/><geom size=".2"/></body>
        <body><joint name="pin"/><geom size=".1" contype="0" conaffinity="0"/></body>
      </worldbody>
      <actuator><general joint="pin" dyntype="filter" dynprm=".1"/></actuator>
      <sensor><jointvel joint="pin"/><framequat objtype="body" objname="ball"/></sensor>
    </mujoco>''')
    return loader.put_model(source)


@pytest.mark.parametrize('nenv', [0, 1, 4, 127, 128, 129, 1031])
@pytest.mark.parametrize('count', [1, 3, 5])
@pytest.mark.parametrize('interleaved', [False, True])
def test_partition(model, nenv, count, interleaved):
    data = loader.make_data(model, nenv, np.float32)
    if interleaved:
        expected = [list(range(core, nenv, count))[::-1] for core in range(count)]
        groups = [np.array(ids, dtype=np.int32) for ids in expected]
    else:
        size, extra = divmod(nenv, count)
        expected = []
        start = 0
        for core in range(count):
            end = start + size + (core < extra)
            expected.append(list(range(start, end)))
            start = end
        groups = count
    plan = environment_shards.build(model, data, groups)
    visits = [0] * nenv
    for core, (part, ids) in enumerate(zip(plan.shards, expected, strict=True)):
        assert part.global_ids == tuple(ids)
        assert part.nenv == len(ids)
        assert part.block == 128
        assert part.padded == 128 * ((len(ids) + 127) // 128)
        for start in range(0, part.padded, 128):
            rows = part.valid(start // 128)
            assert list(rows) == list(range(len(ids)))[start:start + 128]
            for row in rows:
                env = ids[row]
                visits[env] += 1
                assert plan.local(env) == (core, row)
                assert plan.global_id(core, row) == env
        for row in range(len(ids), part.padded):
            with pytest.raises(ValueError):
                plan.global_id(core, row)
        with pytest.raises(ValueError):
            part.valid(part.padded // 128)
    assert visits == [1] * nenv
    plan.check_inverse(expected)


@pytest.mark.parametrize('name,width', [('qpos', 8), ('qvel', 7), ('act', 1), ('sensordata', 5),
                                        ('time', 1), ('contact_frame', 27), ('contact_geom', 6)])
def test_field_boundaries(model, name, width):
    data = loader.make_data(model, 259, np.float32)
    assert getattr(data, name).size == 259 * width
    groups = [range(258, 0, -1), [], [0]]
    plan = environment_shards.build(model, data, groups, G=2)
    assert plan.shards[0].padded == 512
    assert plan.shards[0].valid(1) == range(256, 258)
    for core, ids in enumerate(groups):
        for row, env in enumerate(ids):
            address = plan.field(name, env)
            assert address.shard == core
            assert address.global_span == slice(env * width, (env + 1) * width)
            assert address.local_span == slice(row * width, (row + 1) * width)


@pytest.mark.parametrize('name,width', [('contact_dist', 1), ('contact_geom', 2), ('contact_pos', 3),
                                        ('contact_frame', 9)])
def test_sparse_records(model, name, width):
    data = loader.make_data(model, 4, np.float32)
    assert getattr(data, name).shape[1] == 3
    groups = [[2, 0, 3], [], [1]]
    plan = environment_shards.build(model, data, groups)
    active = [(), (2,), (2, 0), (0, 1, 2)]
    for core, ids in enumerate(groups):
        for row, env in enumerate(ids):
            addresses = plan.records(name, env, active[env])
            for slot, address in zip(active[env], addresses, strict=True):
                assert address.shard == core
                source = np.ravel_multi_index((env, slot, 0), (4, 3, width))
                target = np.ravel_multi_index((row, slot, 0), (len(ids), 3, width))
                assert address.global_span == slice(source, source + width)
                assert address.local_span == slice(target, target + width)


@pytest.mark.parametrize('groups', [0, -1, True, [], [[0, 1], [1, 3]], [[0, 0, 2, 3]], [[0], [2, 3]],
                                    [[0, 1, 2, 4]], [[-1, 1, 2, 3]], [[0, True, 2, 3]], [[0, 1., 2, 3]]])
def test_invalid_partition(model, groups):
    with pytest.raises(ValueError):
        environment_shards.build(model, loader.make_data(model, 4), groups)


@pytest.mark.parametrize('wrong', [[[0, 2], [], [3, 1]], [[2, 0], [3, 1]], [[2, 0], [], [3]],
                                   [[2, 0], [], [3, 1, 0]], [[2, 0], [], [1, 3]]])
def test_wrong_inverse(model, wrong):
    plan = environment_shards.build(model, loader.make_data(model, 4), [[2, 0], [], [3, 1]])
    with pytest.raises(ValueError):
        plan.check_inverse(wrong)


@pytest.mark.parametrize('slots', [[-1], [3], [1, 1], [True], [0.5]])
def test_invalid_slots(model, slots):
    plan = environment_shards.build(model, loader.make_data(model, 4), 2)
    with pytest.raises(ValueError):
        plan.records('contact_pos', 1, slots)


def test_zero_capacity():
    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    plan = environment_shards.build(model, loader.make_data(model, 4), 2)
    for name in ('qpos', 'qvel', 'act', 'sensordata', 'contact_pos'):
        assert plan.field(name, 3) == environment_shards.Address(1, slice(0, 0), slice(0, 0))
    assert plan.records('contact_pos', 3, []) == ()
    with pytest.raises(ValueError):
        plan.records('contact_pos', 3, [0])
    with pytest.raises(ValueError):
        plan.records('time', 0, [])


def test_metadata_only(model):
    class Batch:
        nenv = 4

        def __getattr__(self, name):
            raise AssertionError(f'unexpected state access: {name}')

    ids = np.array([3, 0, 2, 1])
    plan = environment_shards.build(model, Batch(), [ids, []])
    ids[:] = 0
    assert plan.global_id(0, 0) == 3
    assert plan.records('contact_geom', 3, [2])[0].local_span == slice(4, 6)
    for env in (-1, 4, False):
        with pytest.raises(ValueError):
            plan.field('qpos', env)
    for core, row in [(-1, 0), (2, 0), (0, -1), (1, 0)]:
        with pytest.raises(ValueError):
            plan.global_id(core, row)
