"""Material transport selected for the frames ``write`` binds: the segment mass and momentum of the next step and
the stored markers match the operator remapping the committed segments onto the bound grid in material order."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.cable.core.cable_material_transport.reference import Inflow
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import COUNT, close

FEED = dict(density=0.5, velocity=(0.25, 0, 0), marker=(0, 1), scalar=2.0)


def ordered(snapshot, index):
    """Live node slots of one cable in increasing arc and the lower slots of the segments between them."""
    slots = np.flatnonzero(snapshot['node_id'][index] >= 0)
    slots = slots[np.argsort(snapshot['arc'][index][slots], kind='stable')]
    return slots, np.minimum(slots[:-1], slots[1:])


@pytest.mark.simulator
def test_material_transport_rebind():
    from neuron_sim.sim import Sim
    from tests.cable.core.test_step_cable_behaviour import XML

    target, controls = cases.inputs(COUNT, 0, None)
    marker = np.zeros((COUNT, 1, 5, 2), np.float32)
    marker[..., 0] = 1
    sim = Sim(XML, COUNT, 'sim')
    sim.attach(ns.cable.Options(target, cases.MATERIALS, controls, transport='material',
                                parameters={'cable_material_transport': FEED}, state={'cable_marker': marker}))
    sim.step()
    solver = sim.solver('cable')
    last = solver.read()
    stored = solver.read('cable_marker', 'cable_scalar')
    # read() also returns the added fields (cable_marker, cable_scalar); the case builds the next grid from the
    # cable snapshot fields alone.
    bound, controls = cases.inputs(COUNT, 1, {name: last[name] for name in cases.schema.AXES})
    solver.write(target=bound, **controls)
    kept = solver.read('cable_marker')['cable_marker']
    sim.step()
    got = solver.read()
    transport = ops.reference('cable_material_transport')
    feed = Inflow(np.full(2, FEED['density'], np.float32), np.broadcast_to(np.float32(FEED['velocity']), (2, 3)),
                  np.broadcast_to(np.float32(FEED['marker']), (2, 2)), np.full(2, FEED['scalar'], np.float32))
    moved = False
    for index in np.ndindex(bound['cable_id'].shape):
        old, source = ordered(last, index)
        new, place = ordered(bound, index)
        if old.size < 2 or new.size < 2:
            continue
        count = max(old.size, new.size) - 1
        length, new_length, mass, scalar = (np.zeros((1, count), np.float32) for _ in range(4))
        momentum = np.zeros((1, count, 3), np.float32)
        label = np.zeros((1, count, 2), np.float32)
        length[0, :source.size] = np.diff(last['arc'][index][old])
        new_length[0, :place.size] = np.diff(bound['arc'][index][new])
        mass[0, :source.size] = last['mass'][index][source]
        momentum[0, :source.size] = last['momentum'][index][source]
        label[0, :source.size] = stored['cable_marker'][index][source]
        scalar[0, :source.size] = stored['cable_scalar'][index][source]
        payout = np.array([last['arc'][index][old[0]] - bound['arc'][index][new[0]]], np.float32)
        want = transport(length, mass, momentum, label, scalar, payout, feed, new_length)
        moved |= bool(np.any(new_length != length))
        close(got['mass'][index][place], want.mass[0, :place.size])
        close(got['momentum'][index][place], want.momentum[0, :place.size])
        close(kept[index][place], want.marker[0, :place.size])
    assert moved
