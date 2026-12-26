"""Material coarsening as an MPM tool, against the operator on the attached frame."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.core.test_mpm_step_entry import ORIGIN, SPACING
from tests.mpm.wiring.test_mpm_cell_resample import assert_particles, frame_particles, request, uniform
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim

REQUEST = dict(cell=[[[0, 0, 0]], [[0, 0, 0]]], material=[[0], [0]], count=[[1], [1]])


def test_tool_matches_operator():
    sim, _ = scene_sim()
    uniform(sim)
    before = sim.solver('mpm').read()
    returned = sim.tool('mpm_material_coarsen', **REQUEST)
    after = sim.solver('mpm').read()
    mass = before['particle_mass']
    expected = ops.reference('mpm_material_coarsen')(
        frame_particles(before), before['particle_id'], np.zeros((*mass.shape, 1), mass.dtype),
        *request(mass.dtype, **REQUEST).values(), origin=ORIGIN, spacing=SPACING)
    assert (expected.reason == ops.reference('mpm_material_coarsen', 'OK')).all()
    assert expected.retired[0].any()
    assert_particles(after, expected.particles)
    assert_array_equal(after['particle_id'], expected.particle_id)
    assert_array_equal(returned.target_slot, expected.target_slot)
    sim.step()
