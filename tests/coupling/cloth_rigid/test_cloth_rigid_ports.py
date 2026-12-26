"""Cloth-to-rigid exchange ports: declared projection, packing by environment and replaced loads.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cloth.core import cloth_step_state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth_batch_state
from neuron_sim.coupling.cloth_rigid import cloth_rigid_ports as ports
from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import reference as numpy_ref
from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import static as cloth_rigid_exchange
from neuron_sim.runtime import launcher, step_extension
from neuron_sim.sim import Sim


def scene(nenv=1, *, dtype=np.float32, seams=True, split=False):
    points = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, -2, 0]], dtype)
    sides = [[[0, 1], [1, 1]], [[1, 2], [0, 2]]] if seams else ()
    mesh = cloth_batch_state.bind(points, points / 4, np.array([[0, 1, 2], [1, 0, 3]]), 1, 2, 6,
                                  fixed=[True, False, False, False], seam_sides=sides)
    model = cloth_step_state.bind(mesh)
    env = np.arange(5, 5 + nenv)[::-1]
    batch = cloth_batch_state.create(mesh, env, release=split)
    batch.position[batch.count == 6, 5, 2] = 4
    if seams:
        batch.seam_damage[:] = [.25, .75]
    data = cloth_step_state.pack(model, batch)
    data.point_force.fill(17)
    data.total_force.fill(23)
    data.reaction.fill(-9)

    def rows(value):
        return np.broadcast_to(np.array(value, dtype), (nenv, *np.shape(value))).copy()

    rigid = dict(env_id=env[::-1], xpos=rows([[0, 0, 0], [0, 4, 0]]), xquat=rows([[1, 0, 0, 0]] * 2),
                 body_velocity=rows([[0, 0, 1], [0, 0, 0]]), omega=rows([[0, 0, 1], [0, 0, 0]]))
    rigid['xpos'][:, 0, 0] = rigid['env_id']
    order = np.roll(env, 2)
    links = dict(env_id=order, attachment_id=order[:, None] + [2**24, 2**24 + 1], active=[True, True],
                 attachment_face=[0, 1], attachment_seam=[0, -1], body=[0, 0], weights=[[.5, .5, 0], [1, 0, 0]],
                 local_offset=[[0, 1, 0], [0, 0, 1]], stiffness=[2, 1], damping=[1, 0])
    return model, data, rigid, links


def bind(model, data, rigid, links, **kwargs):
    item = ports.extension(model, rigid['xpos'].shape[1], links['attachment_id'].shape[1], segment='joint_advance')
    sim = Sim('<mujoco/>', data.nenv, dtype=data.dtype)
    bound = step_extension.with_extensions(sim._model, item)
    initial = ports.pack(model, data, rigid, links, **kwargs)
    return launcher.bind_batch(bound, sim._data, **initial)


def check_loads(result, env, *, first=True, second=True, split=False):
    for row, key in enumerate(env):
        left = np.array([2 * (key - 1) - 1.25, 2, 1]) if first else np.zeros(3)
        right = np.array([key - 2, 0, -3 if split else 1]) if second else np.zeros(3)
        nodes = np.zeros((6, 3))
        nodes[[0, 1]] = left / 2
        nodes[5 if split else 1] += right
        equal(result.exchange_active_id[row], [2**24 + key if first else -1, 2**24 + key + 1 if second else -1])
        equal(result.exchange_point_force[row], [left, right])
        equal(result.exchange_node_force[row], nodes)
        equal(result.exchange_body_force[row], [-left - right, [0, 0, 0]])
        equal(result.exchange_body_torque[row], [[-left[2], -right[0], left[0]], [0, 0, 0]])


def test_declared_projection_and_commit():
    model, data, rigid, links = scene()
    item = ports.extension(model, 2, 2, segment='joint_advance')
    assert item.phase == 'advance'
    assert item.binding.writes == tuple('exchange_' + name for name in cloth_rigid_exchange.BINDING.writes)
    assert not set(item.binding.reads) & set(item.binding.writes)
    sim = Sim('<mujoco/>')
    step_extension.enable(sim, item, **ports.pack(model, data, rigid, links))
    projected = launcher._ports(sim._model, sim._data, item.binding)
    args = ports.inputs(projected)
    assert tuple(args) == cloth_rigid_exchange.BINDING.reads
    assert all(not value.flags.writeable for value in args.values())
    actual = ports.exchange(projected, numpy_ref.run)
    updates = launcher._outputs(sim._data, projected, actual, item.binding, forward=False)
    committed = sim._data.replace(**updates)
    check_loads(committed, [5])
    equal(sim._data.exchange_active_id, -1)
    equal(committed.exchange_point_position, [[[1, 0, 0], [2, 0, 0]]])
    equal(committed.exchange_point_velocity, [[[.25, 0, 0], [.5, 0, 0]]])
    equal(committed.exchange_target_position, [[[5, 1, 0], [5, 0, 1]]])
    equal(committed.exchange_target_velocity, [[[-1, 0, 1], [0, 0, 1]]])


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shared_body_independent_environment_orders(nenv, dtype):
    model, data, rigid, links = scene(nenv, dtype=dtype)
    current = bind(model, data, rigid, links)
    rigid['xpos'].fill(-1)
    links['attachment_id'].fill(-1)
    result = ports.exchange(current, numpy_ref.run)
    check_loads(result, data.env_id)
    for spec in cloth_step_state.FIELDS:
        name = 'cloth_' + spec.name
        assert getattr(result, name) is getattr(current, name)
        equal(getattr(result, name), getattr(data, spec.name), strict=True)
    equal(result.cloth_point_force, 17)
    equal(result.cloth_total_force, 23)
    equal(result.cloth_reaction, -9)


@pytest.mark.parametrize('release', ['attachment', 'seam', 'face', 'both', 'all'])
def test_release_then_restore(release):
    loaded = ports.exchange(bind(*scene()), numpy_ref.run)
    check_loads(loaded, [5])
    active = [[release != 'all', release not in ('attachment', 'both', 'all')]]
    changed = loaded.replace(exchange_active=np.array(active),
                             cloth_seam_active=np.array([[release not in ('seam', 'both'), True]]),
                             exchange_face_active=np.array([[release != 'face', True]]))
    result = ports.exchange(changed, numpy_ref.run)
    first, second = release == 'attachment', release in ('seam', 'face')
    check_loads(result, [5], first=first, second=second)
    for name in ('point_position', 'point_velocity', 'target_position', 'target_velocity', 'point_force'):
        equal(getattr(result, 'exchange_' + name)[0, [not first, not second]], 0)
    equal(result.cloth_seam_damage, [[.25, .75]])
    equal(result.cloth_seam_active, changed.cloth_seam_active)
    equal(result.exchange_active, changed.exchange_active)
    restored = result.replace(exchange_active=loaded.exchange_active, cloth_seam_active=loaded.cloth_seam_active,
                              exchange_face_active=loaded.exchange_face_active)
    check_loads(ports.exchange(restored, numpy_ref.run), [5])


def test_frame_rebind_by_environment_not_slot():
    model, data, rigid, links = scene(7)
    previous = ports.exchange(bind(model, data, rigid, links), numpy_ref.run)
    links['active'] = np.ones((7, 2), bool)
    links['active'][links['env_id'] == 8] = False
    links['attachment_id'][links['env_id'] == 6, 1] = 37
    data.seam_active[data.env_id == 5, 0] = False
    updated = previous.replace(**ports.pack(model, data, rigid, links))
    result = ports.exchange(updated, numpy_ref.run)
    equal(result.exchange_active_id[5], [2**24 + 6, 37])
    equal(result.exchange_active_id[3], [-1, -1])
    equal(result.exchange_body_force[3], 0)
    equal(result.exchange_body_torque[3], 0)
    equal(result.exchange_node_force[3], 0)
    equal(result.exchange_body_force[6, 0], [-3, 0, -1])
    equal(result.exchange_body_force[[0, 1, 2, 4, 5], 0],
          [[-27.75, -2, -2], [-24.75, -2, -2], [-21.75, -2, -2], [-15.75, -2, -2], [-12.75, -2, -2]])
    equal(result.cloth_seam_damage, previous.cloth_seam_damage)


def test_local_split_and_material_slot_permutation():
    model, data, rigid, links = scene(2, split=[[True], [False]])
    batch = cloth_step_state.unpack(model, data)
    for name in ('face_id', 'faces', 'boundary', 'plastic_stretch', 'previous', 'direction', 'reversal', 'damage',
                 'seam_id', 'seam_edges', 'seam_damage', 'seam_active'):
        value = getattr(batch, name)
        value[0] = value[0, ::-1]
    batch.seam_active[0, 0] = False
    current = bind(model, cloth_step_state.pack(model, batch), rigid, links)
    result = ports.exchange(current, numpy_ref.run)
    equal(result.cloth_faces, [[[5, 4, 3], [0, 1, 2]], [[0, 1, 2], [1, 0, 3]]])
    equal(result.cloth_node_id[0, 4:], [[0, 1], [1, 1]])
    equal(result.cloth_active, [[False], [True]])
    equal(result.cloth_seam_damage, [[.75, .25], [.25, .75]])
    equal(result.exchange_active_id, [[16777222, 16777223], [16777221, 16777222]])
    equal(result.exchange_node_force[0], [[4.375, 1, .5], [4.375, 1, .5], [0]*3, [0]*3, [0]*3, [4, 0, -3]])
    equal(result.exchange_node_force[1], [[3.375, 1, .5], [6.375, 1, 1.5], [0]*3, [0]*3, [0]*3, [0]*3])
    equal(result.exchange_body_force[:, 0], [[-12.75, -2, 2], [-9.75, -2, -2]])


def test_replacement_same_slot_new_object_and_target():
    loaded = ports.exchange(bind(*scene()), numpy_ref.run)
    changed = loaded.replace(exchange_attachment_id=np.array([[0, 1]], np.int32),
                             exchange_active=np.array([[True, False]]), exchange_body=np.array([[1, 0]], np.int32),
                             exchange_attachment_face=np.array([[1, 0]], np.int32),
                             exchange_weights=np.array([[[0, 0, 1], [1, 0, 0]]], np.float32))
    result = ports.exchange(changed, numpy_ref.run)
    equal(result.exchange_active_id, [[0, -1]])
    equal(result.exchange_node_force[0, 3], [-4.5, 14.5, 0])
    equal(result.exchange_node_force[0, [0, 1, 2, 4, 5]], 0)
    equal(result.exchange_body_force, [[[0, 0, 0], [4.5, -14.5, 0]]])
    equal(result.exchange_body_torque, [[[0, 0, 0], [0, 0, -4.5]]])
    equal(result.cloth_seam_damage, [[.25, .75]])


@pytest.mark.parametrize('field', ['attachment_face', 'attachment_seam'])
def test_missing_reference(field):
    model, data, rigid, links = scene()
    links[field][0] = 123
    check_loads(ports.exchange(bind(model, data, rigid, links), numpy_ref.run), [5], first=False)


def test_no_seams():
    current = bind(*scene(seams=False))
    assert current.cloth_seam_damage.size == 0
    check_loads(ports.exchange(current, numpy_ref.run), [5], first=False)


def test_no_attachments():
    model, data, rigid, links = scene(7)
    for name in links.keys() - {'env_id'}:
        links[name] = np.asarray(links[name])[:, :0] if name == 'attachment_id' else np.asarray(links[name])[:0]
    result = ports.exchange(bind(model, data, rigid, links), numpy_ref.run)
    assert result.exchange_active_id.shape == (7, 0)
    equal(result.exchange_body_force, 0)
    equal(result.exchange_body_torque, 0)
    equal(result.exchange_node_force, 0)
    equal(result.cloth_total_force, 23)


@pytest.mark.parametrize('field,value', [('env_id', [5, 5]), ('env_id', [5, 7]), ('active', [1, 1]),
                                         ('attachment_id', [[2**31, 0], [0, 1]]), ('body', [.5, .5])])
def test_invalid_link_snapshot(field, value):
    model, data, rigid, links = scene(2)
    links[field] = value
    with pytest.raises((TypeError, ValueError), match='environment|boolean|int32'):
        ports.pack(model, data, rigid, links)


def test_wrong_material_binding():
    with pytest.raises(ValueError, match='cloth binding'):
        ports.pack(scene()[0], *scene()[1:])


@pytest.mark.simulator
def test_kernel_exchange_released_link():
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import kernel

    current = bind(*scene(7, split=True))
    current.exchange_active[:, 0] = False
    check_loads(ports.exchange(current, kernel.run), current.cloth_env_id, first=False, split=True)
