"""Rotary end supports switched on as a cable term: the angle history after a step matches the operator on the
end frames of the committed snapshot."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_heat import heated
from tests.cable.wiring.test_cable_twist import added, spins

SUPPORT = dict(support=np.eye(3, dtype=np.float32), support_omega=0, stiffness=(0.5, 0.5, 0.25),
               damping=(0.125, 0.125, 0.0625), lower=(-0.25, -0.25, -0.5), upper=(0.25, 0.25, 0.5))


@pytest.mark.simulator
def test_rotary_support_term():
    from neuron_sim.cable.solver import chains

    sim, _, _ = heated(ops.Use('cable_rotary_support', **SUPPORT), state={'cable_spin': spins()})
    state = added(sim, 'cable_material', 'cable_spin', 'cable_support_angle')
    sim.step()
    snapshot = sim.solver('cable').read()
    twist, support = ops.reference('cable_twist'), ops.reference('cable_rotary_support')
    want = np.array(state['cable_support_angle'], copy=True)
    for group in chains(snapshot):
        if not len(group.edges):
            continue
        position = group.nodes(snapshot['position'])
        frames = twist(position, group.edges, group.segments(state['cable_material']), 0, 0, 0, 0, 0)
        ends = [0, len(group.edges) - 1]
        axes = np.stack((frames.director, frames.binormal, frames.tangent), axis=-1)[:, ends]
        node = np.array([0, len(group.edges)], np.int32)
        omega = np.zeros(position.shape, np.float32)
        omega[:, node] = group.segments(state['cable_spin'])[:, ends, None] * frames.tangent[:, ends]
        previous = SimpleNamespace(active=np.ones((len(group.env), 2), bool),
                                   angle=state['cable_support_angle'][group.env, group.cable])
        result = support(axes.astype(np.float32), node, omega, fixed=group.nodes(snapshot['fixed']),
                         previous=previous, **SUPPORT)
        want[group.env, group.cable] = result.angle
    assert np.any(want != 0)
    close(added(sim, 'cable_support_angle')['cable_support_angle'], want)
