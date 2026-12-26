"""APIC split and merge as an MPM tool, against the operator on the attached frame."""

from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.core.test_mpm_step_entry import ORIGIN, SPACING
from tests.mpm.wiring.test_mpm_cell_resample import assert_particles, frame_particles, request
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim

REQUEST = dict(source_slot=[[[0, 1]], [[0, -1]]], target_slot=[[[0, 2]], [[0, 2]]],
               target_weight=[[[.5, .5]], [[.5, .5]]],
               offset=[[[[-.0625, 0, 0], [.0625, 0, 0]]], [[[0, 0, -.0625], [0, 0, .0625]]]])


def test_tool_matches_operator():
    sim, _ = scene_sim()
    before = sim.solver('mpm').read()
    returned = sim.tool('mpm_affine_resample', **REQUEST)
    after = sim.solver('mpm').read()
    mass = before['particle_mass']
    expected = ops.reference('mpm_affine_resample')(
        frame_particles(before), *request(mass.dtype, **REQUEST).values(), (3, 2, 2), ORIGIN, SPACING)
    assert not expected.unhandled.any()
    assert_particles(after, expected.particles)
    assert_array_equal(after['particle_id'], [[41, -1, 42], [41, 19, 42]])
    assert_array_equal(after['grid_mass'], expected.grid_mass.reshape(len(mass), -1))
    assert_array_equal(after['grid_momentum'], expected.grid_momentum.reshape(len(mass), -1, 3))
    assert_array_equal(returned.target_moment, expected.target_moment)
    sim.step()
