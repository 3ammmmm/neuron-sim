"""Torsion switched on as a cable term: the directors and spins after a step match the operator on the
committed snapshot."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import COUNT, close
from tests.cable.wiring.test_cable_heat import heated

TWIST = dict(stiffness=0.5, damping=0.125, inv_inertia=2.0)


def spins(count=COUNT):
    """Axial spins (rad/s) that differ along every cable, on the node slot grid."""
    target, _ = cases.inputs(count, 0, None)
    grid = target['position'].shape[:-1]
    return np.broadcast_to(0.5 + 0.25 * np.arange(grid[-1], dtype=np.float32), grid).copy()


def stepped(snapshot, state, call, updates, segment=()):
    """``state`` (grids by name) with the rows of every live chain with an edge replaced by the outputs of
    ``call(group, rows)`` named in ``updates`` (output -> state name); ``segment`` names segment fields."""
    from neuron_sim.cable.solver import chains

    out = {name: np.array(value, copy=True) for name, value in state.items()}
    for group in chains(snapshot):
        if not len(group.edges):
            continue
        rows = {name: group.segments(value) if name in segment else group.nodes(value)
                for name, value in state.items()}
        result = call(group, rows)
        result = result._asdict() if hasattr(result, '_asdict') else dict(result)
        for output, name in updates.items():
            group.place(out[name], result[output], segment=name in segment)
    return out


def added(sim, *names):
    """The added step fields ``names`` of the cable solver."""
    return sim.solver('cable').read(*names)


@pytest.mark.simulator
def test_twist_term():
    initial = spins()
    sim, _, _ = heated(ops.Use('cable_twist', **TWIST), state={'cable_spin': initial})
    state = added(sim, 'cable_material', 'cable_spin')
    assert np.any(state['cable_material'] != 0)
    sim.step()
    snapshot = sim.solver('cable').read()
    reference = ops.reference('cable_twist')
    want = stepped(snapshot, state, lambda group, rows: reference(
        group.nodes(snapshot['position']), group.edges, rows['cable_material'], rows['cable_spin'],
        TWIST['stiffness'], TWIST['damping'], TWIST['inv_inertia'], cases.DT),
        {'next_material': 'cable_material', 'next_omega': 'cable_spin'}, segment=('cable_material', 'cable_spin'))
    assert np.any(want['cable_spin'] != initial)
    got = added(sim, 'cable_material', 'cable_spin')
    close(got['cable_material'], want['cable_material'])
    close(got['cable_spin'], want['cable_spin'])
