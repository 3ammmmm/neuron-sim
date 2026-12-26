"""Check field transfers against independently indexed environment and object tables."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader, step_extension
from neuron_sim.constraint.maximal import maximal_shard_layout, step_maximal_joint
from neuron_sim.constraint.maximal.maximal_joint_step.static import Joint

CHAIN = (('hinge', 3, 1), ('ball', 0, 3), ('slider', 1, 4), ('fixed', 4, 2))
FORK = (('fixed', 2, 0), ('slider', 2, 4), ('ball', 1, 2), ('hinge', 3, 1))
STATE = ('maximal_xpos', 'maximal_xquat', 'maximal_velocity', 'maximal_omega')
INPUTS = (*STATE, 'maximal_mass', 'maximal_inertia', 'maximal_force', 'maximal_torque',
          'maximal_gravity', 'maximal_beta', 'maximal_fixed', 'maximal_kinematic', 'maximal_active')
OUTPUTS = (*STATE, 'maximal_anchors', 'maximal_anchor_velocity', 'maximal_impulse', 'maximal_no_response')


def batch(count, edges=CHAIN, dtype=np.float32, nbody=5):
    base = loader.put_model(mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'))
    joints = [Joint(kind, (left, right), ((slot, left, -1), (slot, right, 1)))
              for slot, (kind, left, right) in enumerate(edges)]
    model = step_extension.with_extensions(base, step_maximal_joint.extension(nbody, joints))
    return model, launcher.bind_batch(model, loader.make_data(model, count, dtype))


@pytest.mark.parametrize('edges', [CHAIN, FORK, (), (('ball', 4, 0),)])
@pytest.mark.parametrize('count', [1, 5, 129])
def test_ordered_edges(edges, count):
    model, data = batch(count, edges)
    groups = [list(reversed(range(core, count, 3))) for core in range(3)]
    mapping = maximal_shard_layout.build(model, data, groups)
    assert len(mapping.joints) == len(edges)
    for slot, (kind, left, right) in enumerate(edges):
        joint = mapping.joints[slot]
        assert joint.kind == kind
        assert joint.body_id == (left, right)
        assert joint.local_anchor == ((slot, left, -1), (slot, right, 1))
        for core, ids in enumerate(groups):
            for row, env in enumerate(ids):
                ends = mapping.rows.records('maximal_xpos', env, joint.body_id)
                for address, body in zip(ends, (left, right), strict=True):
                    assert address.shard == core
                    assert address.global_span == slice(15 * env + 3 * body, 15 * env + 3 * body + 3)
                    assert address.local_span == slice(15 * row + 3 * body, 15 * row + 3 * body + 3)
                anchor, = mapping.rows.records('maximal_anchors', env, [slot])
                start = (row * len(edges) + slot) * 6
                assert anchor.local_span == slice(start, start + 6)


@pytest.mark.parametrize('count,width', [(0, 1), (7, 1), (131, 1), (259, 2)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_frame_transfers(count, width, dtype):
    model, data = batch(count, FORK, dtype)
    order = np.random.default_rng(823).permutation(count)
    groups = [order[2:], [], order[:2]]
    mapping = maximal_shard_layout.build(model, data, groups, G=width)
    assert set(mapping.rows.shapes) == set(INPUTS + OUTPUTS)
    fields = {name: getattr(data, name) for name in mapping.rows.shapes}
    base = [data.qpos, data.qvel, data.xpos, data.xquat]
    for array in base:
        array.fill(-77)
    for index, array in enumerate(fields.values()):
        array.flat[:] = np.arange(array.size) + 10000 * index
    env, body = np.indices((count, 5))
    data.maximal_fixed[:] = body == env % 5
    data.maximal_kinematic[:] = body == (env + 1) % 5
    data.maximal_active[:] = (env[:, :4] + body[:, :4]) % 2 == 0
    for frame in (0, 1):
        data.maximal_force.fill(0)
        data.maximal_torque.fill(0)
        data.maximal_force[frame::3, 4, 1] = 31 + frame
        data.maximal_torque[frame::2, 0, 2] = -19 - frame
        local = []
        for core, ids in enumerate(groups):
            block = 128 * width
            padded = (len(ids) + block - 1) // block * block
            assert mapping.rows.shards[core].padded == padded
            local.append({name: np.zeros((padded, *array.shape[1:]), array.dtype)
                          for name, array in fields.items()})
        copies = list(mapping.copies())
        assert len(copies) == count * len(INPUTS)
        for move in copies:
            assert move.field in INPUTS
            local[move.shard][move.field].flat[move.destination] = fields[move.field].flat[move.source]
        expected = {name: array.copy() for name, array in fields.items()}
        for core, ids in enumerate(groups):
            for name in INPUTS:
                array = local[core][name]
                np.testing.assert_array_equal(array[:len(ids)], fields[name][ids])
                assert not array[len(ids):].any()
            for index, name in enumerate(OUTPUTS):
                array = local[core][name]
                array.fill(True if array.dtype == bool else -999)
                values = np.arange(array[:len(ids)].size).reshape(array[:len(ids)].shape)
                array[:len(ids)] = (values + frame) % 3 == 1 if array.dtype == bool else (
                    values + 100000 * core + 10000 * index + frame)
                expected[name][ids] = array[:len(ids)]
        moves = list(mapping.restores(groups, [mapping.joints] * len(groups)))
        assert len(moves) == count * len(OUTPUTS)
        for move in moves:
            assert move.field in OUTPUTS
            fields[move.field].flat[move.destination] = local[move.shard][move.field].flat[move.source]
        for name, array in fields.items():
            np.testing.assert_array_equal(array, expected[name])
        for array in base:
            assert np.all(array == -77)


@pytest.mark.parametrize('fault', ['ends', 'order', 'frame', 'rows', 'missing'])
def test_reject_before_first_restore(fault):
    model, data = batch(3)
    groups = [[2, 0], [1]]
    mapping = maximal_shard_layout.build(model, data, groups)
    joints = list(mapping.joints)
    topologies = [mapping.joints, joints]
    if fault == 'ends':
        joints[0] = joints[0]._replace(body_id=(1, 3))
    elif fault == 'order':
        joints.reverse()
    elif fault == 'frame':
        joints[2] = joints[2]._replace(local_axis=(1, 0, 0))
    elif fault == 'rows':
        groups[0].reverse()
    else:
        topologies.pop()
    with pytest.raises(ValueError):
        next(mapping.restores(groups, topologies))


def test_model_ownership_and_field_contract():
    model, data = batch(5)
    other, _ = batch(5, FORK)
    with pytest.raises(ValueError, match='bound'):
        maximal_shard_layout.build(other, data, 2)
    with pytest.raises(ValueError, match='bound'):
        maximal_shard_layout.build(model, loader.make_data(model, 5), 2)
    with pytest.raises(ValueError, match='maximal_xpos'):
        maximal_shard_layout.build(model, data.replace(maximal_xpos=data.xpos), 2)
    with pytest.raises(ValueError, match='maximal_fixed'):
        maximal_shard_layout.build(model, data.replace(maximal_fixed=data.maximal_fixed.astype(int)), 2)


@pytest.mark.parametrize('name', ['xpos', 'xquat'])
def test_same_shape_pose_is_independent(name):
    model, data = batch(2, (('ball', 1, 0),), nbody=2)
    mapping = maximal_shard_layout.build(model, data, 2)
    assert name not in mapping.rows.shapes
    aliased = data.replace(**{'maximal_' + name: getattr(data, name)[::-1]})
    with pytest.raises(ValueError, match='overlaps base state'):
        maximal_shard_layout.build(model, aliased, 2)
