"""Section shear switched on as a cable term: before the step its nodal force reaches the external force of
the bound frame."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import COUNT, close, placed
from tests.cable.wiring.test_cable_heat import heated
from tests.cable.wiring.test_cable_twist import added

SHEAR = dict(stiffness=(0.5, 0.25), damping=(0.125, 0.0625))


def section_spins(count=COUNT):
    """World angular velocities of the sections that differ along every cable."""
    target, _ = cases.inputs(count, 0, None)
    grid = target['position'].shape[:-1]
    slots = np.arange(grid[-1], dtype=np.float32)[:, None]
    return np.broadcast_to(np.array([0.25, -0.5, 0.125], np.float32) * (1 + slots), (*grid, 3)).copy()


def node_mean(values):
    """The mean of the section values that meet at each node."""
    total = np.zeros((values.shape[0], values.shape[1] + 1, *values.shape[2:]), values.dtype)
    total[:, :-1] += values
    total[:, 1:] += values
    count = np.full(total.shape[1], 2, values.dtype)
    count[[0, -1]] = 1
    return total / count[:, None]


@pytest.mark.simulator
def test_shear_term():
    omega = section_spins()
    sim, target, _ = heated(ops.Use('cable_shear', **SHEAR), state={'cable_section_omega': omega})
    quat = added(sim, 'cable_section_quat')['cable_section_quat']
    bound = sim._data.controls.copy()
    reference = ops.reference('cable_shear')
    force = placed(target, lambda group: reference(
        group.nodes(target['position']), group.edges, group.nodes(target['velocity']), group.segments(quat),
        node_mean(group.segments(omega)), group.segments(target['reference_length']), SHEAR['stiffness'],
        SHEAR['damping']), nodes=('node_force',))['node_force']
    assert np.any(force != 0)
    sim.step()
    controls = sim._data.controls
    close(controls[..., 1:4], bound[..., 1:4] + force)
    equal(controls[..., 0], bound[..., 0])
