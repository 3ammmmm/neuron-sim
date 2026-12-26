"""Independent material addresses and exact axis-aligned exchange loads.
"""

import inspect

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cable.core import cable_step_state as cable
from neuron_sim.cable.core.cable_batch_state import reference as batch
from neuron_sim.coupling.cable_rigid import cable_rigid_ports as ports
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import reference as numpy_ref
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import static as exchange

MODEL = cable.Dimensions(1, 4)
MATERIALS = {37: batch.Binding(1, 0, 1)}


def grid(count=1, *, reverse=False, arcs=(2, 4, 8), ids=(71, 18, 39)):
    state = batch.empty(count, 1, 4, np.float32)
    state.cable_id[:] = 37
    state.reverse[:] = reverse
    slots = [3, 2, 0] if reverse else [0, 2, 3]
    state.node_id[..., slots] = ids
    state.arc[..., slots] = arcs
    state.position[..., slots, 0] = [0, 1, 4]
    state.fixed[..., slots[0]] = True
    state.reference_length[:] = [5, 0, 6]
    length = np.broadcast_to(np.array([9, 0, 7], np.float32), state.mass.shape)
    return cable.pack(MODEL, state, length=length, moving=np.tile([[[True, False]]], (count, 1, 1)))


def inputs(count=1, frame=0, shared=False):
    def rows(value, kind=np.float32):
        return np.repeat(np.array(value, kind)[None], count, axis=0)

    return dict(connection_id=rows([101, 102], int), target_cable=rows([37, 37], int),
                target_node=rows([71, 39], int), coordinate=rows([-9, -8]), body_id=rows([0, 0 if shared else 1], int),
                anchor=rows([[-1, 0, 0], [3 if shared else 2, 0, 0]]), rest_length=rows([1, 1]),
                stiffness=rows([2, 3]), damping=rows([0, 0]), xpos=rows([[1, 3, 0], [2, 5, 0]]),
                xquat=rows([[1, 0, 0, 0]] * 2), body_velocity=rows([[0, 0, 0]] * 2), omega=rows([[0, 0, 0]] * 2),
                dt=rows(.25), frame=rows(frame, int), arc_frame=rows(frame, int))


def run(state, external, previous=None, loads='force'):
    bound = ports.bind_exchange(MODEL, state, external, previous=previous)
    result = numpy_ref.run(*(getattr(bound.data, name) for name in exchange.BINDING.reads))
    return ports.commit(bound, result, loads=loads)


@pytest.mark.simulator
def test_real_ports():
    from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import kernel as device

    assert ports.BINDING is exchange.BINDING is device.BINDING is numpy_ref.BINDING
    assert tuple(inspect.signature(device.pack).parameters) == exchange.BINDING.reads
    assert ports.CURRENT == ('cable_id', 'reverse', 'node_id', 'arc', 'position', 'velocity')
    assert set(ports.CURRENT) <= set(cable.BINDING.writes)
    assert ports.HISTORY == ('committed', 'history_id', 'history_impulse')
    assert ports.CURRENT + ports.INPUTS + ports.HISTORY == exchange.BINDING.reads
    state, external = grid(), inputs()
    data = ports.bind_exchange(MODEL, state, external).data
    for name in exchange.BINDING.reads[:6]:
        equal(getattr(data, name), state[name])
    for name, value in external.items():
        equal(getattr(data, name), value)
    equal(data.committed, -1)
    equal(data.history_id, -1)
    equal(data.history_impulse, 0)


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_material_table(count, reverse):
    state = grid(count, reverse=reverse)
    state['arc'] += np.arange(count)[:, None, None]
    state['cable_id'][:, 0] += np.arange(count)
    table = ports.material_map(MODEL, state)
    for env in range(count):
        start, end = (3, 0) if reverse else (0, 3)
        equal(table.endpoint_slots[env, 0], [start, end])
        assert table.intervals[env] == {(37 + env, 2 + env, 4 + env): (0, start, 2),
                                        (37 + env, 4 + env, 8 + env): (0, 2, end)}
        equal(state['node_id'][env, 0, [start, end]], [71, 39])
        equal(state['endpoint_fixed'][env, 0], [True, False])


def test_cable_slot_swap_empty_and_singleton():
    model = cable.Dimensions(3, 3)
    state = batch.empty(2, 3, 3, np.float32)
    state.cable_id[:] = [[37, 19, -1], [19, 37, -1]]
    state.node_id[:, :2] = [[4, 6, 8], [-1, 8, -1]]
    state.arc[:, :2] = [[1, 2, 3], [0, 7, 0]]
    state.reference_length[:, 0] = 1
    data = cable.pack(model, state, length=state.mass)
    table = ports.material_map(model, data)
    equal(table.endpoint_slots, [[[0, 2], [1, 1], [-1, -1]]] * 2)
    assert table.intervals == ({(37, 1, 2): (0, 0, 1), (37, 2, 3): (0, 1, 2)},
                               {(19, 1, 2): (0, 0, 1), (19, 2, 3): (0, 1, 2)})


@pytest.mark.simulator
@pytest.mark.parametrize('loads', ['force', 'impulse'])
@pytest.mark.parametrize('shared', [False, True])
@pytest.mark.parametrize('reverse', [False, True])
def test_two_ends_once(reverse, shared, loads):
    state = grid(reverse=reverse)
    state['node_force'][:] = 123
    state['reaction'][:] = 456
    result = run(state, inputs(shared=shared), loads=loads)
    slots = [3, 0] if reverse else [0, 3]
    equal(result.links['left'], [slots])
    equal(result.links['right'], [slots])
    equal(result.links['body_id'], [[0, 0 if shared else 1]])
    equal(result.links['material'], [[2, 8]])
    node = np.zeros((1, 1, 4, 3))
    node[0, 0, slots, 1] = [4, 6 if shared else 12]
    force = np.array([[[0, -10, 0], [0, 0, 0]]] if shared else [[[0, -4, 0], [0, -12, 0]]])
    torque = np.array([[[0, 0, -14], [0, 0, 0]]] if shared else [[[0, 0, 4], [0, 0, -24]]])
    names = (('node_force', 'body_force', 'body_torque') if loads == 'force' else
             ('node_impulse', 'body_impulse', 'angular_impulse'))
    assert tuple(result.loads) == names
    for name, expected in zip(names, (node, force, torque), strict=True):
        equal(result.loads[name], expected * (1 if loads == 'force' else .25))
    equal(result.cable['node_force'], 123)
    equal(result.cable['reaction'], 456)


@pytest.mark.simulator
def test_reeling_versions_and_exit():
    from neuron_sim.cable.core import cable_step_entry as entry

    external = inputs()
    external['target_node'][0, 1] = -1
    external['coordinate'][0, 1] = 5
    previous = run(grid(), external)
    equal(previous.links['left'], [[0, 2]])
    equal(previous.links['fraction'], [[0, .25]])
    target = grid(reverse=True, arcs=(3, 7, 9), ids=(72, 18, 39))
    target['length'][:] = [2, 0, 1]
    packed = ports.bind_step(MODEL, target, MATERIALS, .25, previous=previous)
    assert all(hasattr(packed, name) for name in entry.BINDING.reads + entry.BINDING.writes)
    equal(packed.old[0, 0, :, 0], [2, 0, 4, 8])
    equal(packed.initial[0, 0, :, 0], [9, 0, 7, 3])
    equal(packed.controls[0, 0, :, 10], [2, 0, 1, 0])
    equal(packed.supports[0, 0, :, 0], [72, 39])
    equal(packed.supports[0, 0, :, 3], [1, 0])
    diagnostics = np.zeros_like(packed.initial)
    diagnostics[0, 0, :, 9] = [2.5, 0, .75, 0]
    restored = packed.initial.copy()
    restored[0, 0, 2, 1] = 2
    current = entry.unpack(MODEL, target, packed.replace(restored=restored, diagnostics=diagnostics))
    external['frame'][:] = external['arc_frame'][:] = 1
    bound = ports.bind_exchange(MODEL, current, external, previous=previous)
    assert bound.material.intervals == ({(37, 3, 7): (0, 3, 2), (37, 7, 9): (0, 2, 0)},)
    equal(bound.data.position[0, 0, 2], [2, 0, 0])
    equal(bound.data.history_id, [[101, 102]])
    moved = run(current, external, previous)
    equal(moved.links['left'], [[-1, 3]])
    equal(moved.links['right'], [[-1, 2]])
    equal(moved.links['segment_slot'], [[-1, 2]])
    equal(moved.links['fraction'], [[0, .5]])
    equal(moved.cable['length'], [[[2.5, 0, .75]]])
    equal(moved.history['history_id'], [[-1, 102]])
    equal(moved.history['history_impulse'][0, 0], 0)
    external['frame'][:] = external['arc_frame'][:] = 2
    exited = run(grid(arcs=(6, 7, 8)), external, moved)
    equal(exited.history['history_id'], [[101, -1]])
    equal(exited.history['history_impulse'][0, :, 1], [1, 0])
    equal(exited.links['body_id'], [[0, -1]])
    equal(exited.loads['body_force'][0, 1], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('reverse', [False, True])
def test_material_knot_and_terminal(reverse):
    external = inputs()
    external['target_node'][:] = -1
    external['coordinate'][:] = [4, 8]
    bound = ports.bind_exchange(MODEL, grid(reverse=reverse), external)
    result = numpy_ref.run(*(getattr(bound.data, name) for name in exchange.BINDING.reads))
    current = ports.commit(bound, result)
    equal(current.links['fraction'], [[0, 1]])
    equal(current.links['left'], [[2, 2]])
    equal(current.links['right'], [[0, 0]] if reverse else [[3, 3]])
    equal(current.links['segment_slot'], [[0, 0]] if reverse else [[2, 2]])
    with pytest.raises(ValueError, match='material interval'):
        ports.commit(bound, result._replace(left=result.right, right=result.left))


@pytest.mark.simulator
def test_singleton_and_empty_material_links():
    state = batch.empty(2, 1, 4, np.float32)
    state.cable_id[:] = 37
    state.node_id[0, 0, 2] = 71
    state.arc[0, 0, 2] = 2
    external = inputs(2)
    external['target_node'][:, 1] = -1
    external['coordinate'][:, 1] = 2
    current = run(cable.pack(MODEL, state, length=state.mass), external)
    equal(current.links['active'], [[True, True], [False, False]])
    equal(current.links['left'], [[2, 2], [-1, -1]])
    equal(current.links['right'], [[2, 2], [-1, -1]])
    equal(current.links['segment_slot'], -1)


@pytest.mark.simulator
def test_disable_replace_and_reorder():
    first = run(grid(), inputs(shared=True))
    second = inputs(frame=1, shared=True)
    second['connection_id'][0, 0] = -1
    released = run(grid(), second, first)
    equal(released.loads['body_force'], [[[0, -6, 0], [0, 0, 0]]])
    equal(released.history['history_impulse'][0, :, 1], [0, 3])
    third = inputs(frame=2)
    third['connection_id'][0, 1] = 999
    replaced = run(grid(), third, released)
    equal(replaced.history['history_id'], [[101, 999]])
    equal(replaced.history['history_impulse'][0, :, 1], [1, 3])
    fourth = inputs(frame=3)
    for name in ('connection_id', 'target_node', 'body_id', 'anchor', 'stiffness'):
        fourth[name] = third[name][:, ::-1].copy()
    reordered = run(grid(), fourth, replaced)
    equal(reordered.history['history_id'], [[999, 101]])
    equal(reordered.history['history_impulse'][0, :, 1], [6, 2])


@pytest.mark.simulator
def test_same_slots_new_cable_and_missing_cable():
    first = run(grid(2), inputs(2))
    changed = grid(2)
    changed['cable_id'][:] = 59
    external = inputs(2, frame=1)
    external['target_cable'][1] = 59
    external['connection_id'][1] = [201, 202]
    current = run(changed, external, first)
    equal(current.links['cable_slot'], [[-1, -1], [0, 0]])
    equal(current.links['body_id'], [[-1, -1], [0, 1]])
    equal(current.history['history_id'], [[-1, -1], [201, 202]])
    equal(current.history['history_impulse'][..., 1], [[0, 0], [1, 3]])
    for load in current.loads.values():
        equal(load[0], 0)


@pytest.mark.simulator
def test_simulated_step_to_exchange():
    from neuron_sim.cable.core import cable_step_entry as entry
    from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import kernel as device
    from tests.support import kernel_contract_checks as _testing

    target = grid(reverse=True)
    packed = ports.bind_step(MODEL, target, MATERIALS, .25, speed=1)
    with _testing.simulator_only():
        result = entry.build(MODEL, iterations=1).simulate(packed)
    state = entry.unpack(MODEL, target, result)
    bound = ports.bind_exchange(MODEL, state, inputs())
    with _testing.simulator_only():
        exchanged = device.build(1, 4, 2, 2).simulate(bound.data)
    committed = ports.commit(bound, device.unpack(exchanged))
    equal(committed.cable['length'][0, 0, [0, 2]], [9.25, 7.25])
    equal(committed.links['left'], [[3, 0]])
    equal(committed.links['right'], [[3, 0]])
    equal(committed.history['history_id'], [[101, 102]])
    for name in ('node_force', 'body_force', 'body_torque'):
        equal(committed.loads[name], getattr(exchanged, name))
    assert np.all(committed.loads['body_force'][0, :, 1] < 0)


@pytest.mark.simulator
@pytest.mark.parametrize('name,value', [('body_id', 1), ('target_node', 18), ('target_cable', 19)])
def test_same_id_different_source(name, value):
    first = run(grid(), inputs())
    changed = inputs(frame=1)
    changed[name][0, 0] = value
    with pytest.raises(ValueError, match='fresh connection_id'):
        ports.bind_exchange(MODEL, grid(), changed, previous=first)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['arc_frame', 'frame', 'connection_id', 'body_id', 'arc', 'history_id'])
def test_invalid_binding(fault):
    first = run(grid(), inputs())
    external = inputs(frame=1)
    if fault == 'frame':
        external['frame'][:] = external['arc_frame'][:] = 0
    elif fault in ('arc', 'history_id'):
        external[fault] = np.zeros(1)
    else:
        external[fault][:] = 9
    with pytest.raises(ValueError):
        ports.bind_exchange(MODEL, grid(), external, previous=first)


@pytest.mark.simulator
def test_independent_commit_and_bad_output():
    state = grid()
    bound = ports.bind_exchange(MODEL, state, inputs())
    result = numpy_ref.run(*(getattr(bound.data, name) for name in exchange.BINDING.reads))
    with pytest.raises(ValueError, match='force or impulse'):
        ports.commit(bound, result, loads='both')
    with pytest.raises(ValueError, match='body_torque'):
        ports.commit(bound, result._replace(body_torque=result.body_torque[:, :1]))
    with pytest.raises(ValueError, match='frame'):
        ports.commit(bound, result._replace(committed=np.array([1])))
    committed = ports.commit(bound, result)
    state['arc'][:] = 0
    result.history_id[:] = 0
    result.node_force[:] = 0
    equal(committed.cable['arc'], [[[2, 0, 4, 8]]])
    equal(committed.history['history_id'], [[101, 102]])
    equal(committed.loads['node_force'][0, 0, :, 1], [4, 0, 0, 12])
