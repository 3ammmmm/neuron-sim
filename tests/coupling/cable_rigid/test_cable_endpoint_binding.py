"""Exact addresses, off-center reactions and identity across remeshing.
"""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cable.core import cable_step_state as cable
from neuron_sim.cable.core.cable_batch_state import reference as batch
from neuron_sim.coupling.cable_rigid import cable_endpoint_binding as binding
from neuron_sim.coupling.cable_rigid.cable_endpoint_binding import EndpointBinding
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import reference as numpy_ref

MODEL = cable.Dimensions(2, 4)
LOW = EndpointBinding(101, 37, 90, (-1, 0, 0), end=0)
HIGH = EndpointBinding(102, 37, 42, (2, 0, 0), end=1)
MARK = EndpointBinding(103, 37, 90, (-1, 0, 0), coordinate=5)


def grid(count=1, *, swapped=False, arcs=(1, 3, 7, 9), fixed=False):
    state = batch.empty(count, 2, 4, np.float32)
    state.cable_id[:] = [19, 37] if swapped else [37, 19]
    state.reference_length[:] = 1
    state.node_id[:] = [71, 18, 39, 72]
    state.arc[:] = [0, 2, 4, 6]
    slot = int(swapped)
    state.reverse[:, slot] = swapped
    state.arc[:, slot] = arcs[::-1] if swapped else arcs
    state.node_id[:, slot] = [88, 71, 72, 99] if swapped else [71, 18, 39, 72]
    state.fixed[:, slot, 3 if swapped else 0] = fixed
    return cable.pack(MODEL, state, length=state.reference_length)


def inputs(count, links, frame=0, bodies=(90, 42)):
    poses = {90: [1, 3, 0], 42: [-2, 5, 0]}
    xpos = np.tile(np.array([poses[key] for key in bodies], np.float32), (count, 1, 1))
    ones = np.ones((count, links), np.float32)
    return dict(rest_length=ones, stiffness=2 * ones, damping=0 * ones, xpos=xpos,
                xquat=np.tile(np.array([1, 0, 0, 0], np.float32), (count, len(bodies), 1)),
                body_velocity=np.zeros_like(xpos), omega=np.zeros_like(xpos), dt=.25,
                frame=np.full(count, frame), arc_frame=np.full(count, frame))


def bind(state, mounts, frame=0, bodies=(90, 42), previous=None):
    external = inputs(len(state['arc']), len(mounts), frame, bodies)
    return binding.bind_exchange(MODEL, state, mounts, bodies, external, previous=previous)


def run(frame):
    data = frame.exchange.data
    return frame.commit(numpy_ref.run(*(getattr(data, name) for name in numpy_ref.BINDING.reads)))


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('shared', [False, True])
def test_remesh_reuses_old_ids_inside_and_reorders_bodies_and_links(count, shared):
    high = replace(HIGH, rigid_id=90, anchor=(-1, 2, 0)) if shared else HIGH
    first = run(bind(grid(count), [LOW, high]))
    equal(first.exchange.links['target_node'], np.tile([71, 72], (count, 1)))
    second = bind(grid(count, swapped=True, arcs=(-2, 1, 3, 11)), [high, LOW], 1, (42, 90), first)
    data = second.exchange.data
    equal(data.anchor, np.tile([high.anchor, LOW.anchor], (count, 1, 1)))
    result = run(second).exchange
    equal(result.links['cable_slot'], 1)
    for name, expected in dict(connection_id=[102, 101], target_node=[88, 99], material=[11, -2],
                               left=[0, 3], right=[0, 3], body_id=[int(shared), 1]).items():
        equal(result.links[name], np.tile(expected, (count, 1)))
    equal(result.history['history_impulse'][..., 1], np.tile([4, 2], (count, 1)))
    equal(result.loads['body_force'][..., 1], np.tile([0, -12] if shared else [-8, -4], (count, 1)))
    equal(result.loads['body_torque'][..., 2], np.tile([0, 12] if shared else [-16, 4], (count, 1)))
    equal(result.loads['node_force'][:, 1, :, 1], np.tile([8, 0, 0, 4], (count, 1)))
    equal(result.loads['node_force'][:, 0], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('swapped', [False, True])
def test_payout_and_retraction_cross_knots_exit_and_return(swapped):
    previous = None
    cases = [((4, 6, 8, 10), 0, .5), ((2, 5, 7, 9), 1, 0), ((0, 1, 3, 7), 2, .5),
             ((0, 1, 3, 5), 2, 1), ((0, 1, 3, 4), None, 0), ((4, 6, 8, 10), 0, .5)]
    for step, (arcs, segment, fraction) in enumerate(cases):
        frame = bind(grid(swapped=swapped, arcs=arcs), [MARK], step, previous=previous)
        equal(frame.exchange.data.target_node, -1)
        equal(frame.exchange.data.coordinate, 5)
        previous = run(frame)
        result = previous.exchange
        equal(result.links['active'], segment is not None)
        equal(result.history['history_impulse'][0, 0, 1], [1, 2, 3, 4, 0, 1][step])
        if segment is None:
            equal(result.history['history_id'], -1)
            equal(result.loads['node_force'], 0)
            continue
        left = 3 - segment if swapped else segment
        right = left - 1 if swapped else left + 1
        equal(result.links['left'], left)
        equal(result.links['right'], right)
        equal(result.links['fraction'], fraction)
        weights = np.zeros(4)
        weights[[left, right]] = [1 - fraction, fraction]
        equal(result.loads['node_force'][0, int(swapped), :, 1], weights * 4)


@pytest.mark.simulator
def test_fixed_world_end_does_not_load_a_body():
    world = replace(LOW, rigid_id=None, anchor=(0, 0, 0))
    result = run(bind(grid(fixed=True), [world, HIGH])).exchange
    equal(result.links['active'], [[False, True]])
    equal(result.history['history_id'], [[-1, 102]])
    equal(result.loads['body_force'][0, 0], 0)
    equal(result.cable['endpoint_fixed'][0, 0], [True, False])
    with pytest.raises(ValueError, match='fixed world'):
        bind(grid(), [world])


@pytest.mark.simulator
def test_local_mount_rotates_with_body_and_keeps_snapshot_stamp():
    external = inputs(1, 1, 7)
    external['xquat'][0, 0] = [0, 0, 0, 1]
    external['omega'][0, 0] = [0, 0, 2]
    frame = binding.bind_exchange(MODEL, grid(), [LOW], [90, 42], external)
    data = frame.exchange.data
    result = numpy_ref.run(*(getattr(data, name) for name in numpy_ref.BINDING.reads))
    equal(result.anchor_position, [[[2, 3, 0]]])
    equal(result.anchor_velocity, [[[0, 2, 0]]])
    external['arc_frame'][:] = 6
    with pytest.raises(ValueError, match='stale interval'):
        binding.bind_exchange(MODEL, grid(), [LOW], [90, 42], external)


@pytest.mark.simulator
def test_mixed_rows_missing_cable_and_empty_grid():
    state = grid(3)
    state['cable_id'][1, 0] = 44
    state['node_id'][2, 0] = -1
    state['endpoint_id'][2, 0] = -1
    result = run(bind(state, [LOW, MARK])).exchange
    equal(result.links['active'], [[True, True], [False, False], [False, False]])
    equal(result.loads['body_force'][1:], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('change', [dict(end=1), dict(cable_id=19), dict(rigid_id=42),
                                    dict(anchor=(0, 1, 0)), dict(end=None, coordinate=1)])
def test_replacing_mount_requires_new_identity(change):
    first = run(bind(grid(), [LOW]))
    other = replace(LOW, **change)
    with pytest.raises(ValueError, match='fresh connection_id'):
        bind(grid(), [other], 1, previous=first)
    result = run(bind(grid(), [replace(other, connection_id=501)], 1, previous=first))
    equal(result.exchange.history['history_id'], 501)


@pytest.mark.parametrize('change', [dict(end=-1), dict(end=None), dict(coordinate=0), dict(anchor=None),
                                    dict(anchor=[0, np.inf, 1]), dict(end=None, coordinate=np.nan),
                                    dict(rigid_id=-1), dict(connection_id=True), dict(cable_id=2**31)])
def test_invalid_descriptor(change):
    with pytest.raises(ValueError):
        replace(LOW, **change)


def test_ambiguous_identity_tables():
    with pytest.raises(ValueError, match='duplicate connection'):
        bind(grid(), [LOW, LOW])
    with pytest.raises(ValueError, match='duplicate physical'):
        bind(grid(), [LOW, replace(HIGH, end=0)])
    with pytest.raises(ValueError, match='rigid identity'):
        bind(grid(), [LOW], bodies=(90, 90))
    with pytest.raises(ValueError, match='unknown rigid'):
        bind(grid(), [replace(LOW, rigid_id=7)])


@pytest.mark.simulator
@pytest.mark.parametrize('speed', [-1, 1])
def test_device_resolves_material_and_current_end(speed):
    from neuron_sim.cable.core import cable_step_entry as entry
    from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import kernel as device
    from tests.support import kernel_contract_checks as _testing

    target = grid(swapped=True)
    materials = {key: batch.Binding(1, 0, 1) for key in (19, 37)}
    packed = entry.bind(MODEL, target, materials, .25, previous=grid(), speed=speed)
    with _testing.simulator_only():
        stepped = entry.build(MODEL, iterations=1).simulate(packed)
    current = entry.unpack(MODEL, target, stepped)
    equal(current['length'], 1 + .25 * speed)
    frame = bind(current, [LOW, MARK])
    with _testing.simulator_only():
        output = device.build(2, 4, 2, 2).simulate(frame.exchange.data)
    result = frame.commit(device.unpack(output)).exchange
    equal(result.links['target_node'], [[99, -1]])
    equal(result.links['left'], [[3, 2]])
    equal(result.links['right'], [[3, 1]])
    equal(result.links['fraction'], [[0, .5]])
