"""Moving-frame remeshing as an MPM tool (static grid frame), against the operator on the attached frame."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.core.test_mpm_step_entry import ORIGIN, SPACING
from tests.mpm.wiring.test_mpm_cell_resample import FIELDS, frame_particles, request, uniform
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim

REQUEST = dict(cell=[[[0, 0, 0]], [[0, 0, 0]]], material=[[0], [0]], survivors=[[1], [1]], parent_id=[[-1], [-1]],
               count=[[0], [0]], fraction=[[[0]], [[0]]], offset=[[[[0, 0, 0]]], [[[0, 0, 0]]]])


def test_tool_matches_operator():
    sim, _ = scene_sim()
    uniform(sim)
    before = sim.solver('mpm').read()
    returned = sim.tool('mpm_frame_remesh', **REQUEST)
    after = sim.solver('mpm').read()
    mass = before['particle_mass']
    valid = before['particle_valid']
    particles = frame_particles(before)
    local = particles._replace(particle_position=np.where(valid[..., None], particles.particle_position - ORIGIN,
                                                          particles.particle_position))
    Frame = ops.reference('mpm_moving_grid', 'Frame')
    frame = Frame(*(np.broadcast_to(np.asarray(value, mass.dtype), (len(mass), len(value))).copy()
                    for value in (ORIGIN, (1, 0, 0, 0), (0, 0, 0), (0, 0, 0))))
    arrays = request(mass.dtype, **REQUEST)
    arrays['parent_id'] = arrays['parent_id'].astype(before['particle_id'].dtype)
    expected = ops.reference('mpm_frame_remesh')(
        local, before['particle_id'], np.zeros((*mass.shape, 1), mass.dtype), valid, frame, frame,
        *arrays.values(), SPACING, (3, 2, 2), ORIGIN)
    assert expected.committed.all() and expected.retired[0].any()
    for name, field in FIELDS:
        assert_array_equal(after[name], getattr(expected.world, field))
    assert_array_equal(after['particle_id'], expected.particle_id)
    assert_array_equal(returned.target_slot, expected.target_slot)
    sim.step()
