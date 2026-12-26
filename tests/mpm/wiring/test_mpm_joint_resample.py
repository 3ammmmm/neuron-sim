"""Joint merge and split as an MPM tool, against the operator on the attached frame."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.core.test_mpm_step_entry import ORIGIN, SPACING
from tests.mpm.wiring.test_mpm_cell_resample import assert_particles, frame_particles, request, uniform
from tests.mpm.wiring.test_mpm_thermal_remesh import CURVE_KEYWORDS, expected_remesh, thermal_sim
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim

REQUEST = dict(merge_slot=[[[0, 1]], [[-1, -1]]], parent_slot=[[0], [0]], count=[[0], [2]],
               fraction=[[[0, 0]], [[.5, .5]]], offset=[[[[0, 0, 0], [0, 0, 0]]], [[[-.0625, 0, 0], [.0625, 0, 0]]]])


def test_tool_matches_operator():
    sim, _ = scene_sim()
    uniform(sim)
    before = sim.solver('mpm').read()
    returned = sim.tool('mpm_joint_resample', **REQUEST)
    after = sim.solver('mpm').read()
    mass = before['particle_mass']
    ok = ops.reference('mpm_joint_resample', 'OK')
    expected = ops.reference('mpm_joint_resample', 'mpm_joint_resample')(
        frame_particles(before), before['particle_id'], np.zeros((*mass.shape, 1), mass.dtype),
        np.full(len(mass), 41, before['particle_id'].dtype), *request(mass.dtype, **REQUEST).values(),
        grid_shape=(3, 2, 2), origin=ORIGIN, spacing=SPACING)
    assert expected.merge_reason[0, 0] == ok and expected.split_reason[1, 0] == ok
    assert_particles(after, expected.particles)
    assert_array_equal(after['particle_id'], expected.particle_id)
    assert_array_equal(after['grid_mass'], expected.grid_mass.reshape(len(mass), -1))
    assert_array_equal(after['grid_momentum'], expected.grid_momentum.reshape(len(mass), -1, 3))
    assert_array_equal(returned['resample'].retired, expected.retired)
    assert returned['thermal'] is None
    sim.step()


def test_tool_carries_attached_temperature():
    """Environment 0 merges slots 0 and 1 (each moves its whole mass); environment 1 splits slot 0 in halves."""
    sim = thermal_sim()
    uniform(sim)
    before = sim.solver('mpm').read()
    returned = sim.tool('mpm_joint_resample', **REQUEST, **CURVE_KEYWORDS)
    after = sim.solver('mpm').read()
    resample = returned['resample']
    ok = ops.reference('mpm_joint_resample', 'OK')
    assert resample.merge_reason[0, 0] == ok and resample.split_reason[1, 0] == ok
    merged, children = resample.merge_target[0, 0], resample.child_slot[1, 0]
    source = np.array([[0, 1], [0, 0]])
    target = np.array([[merged, merged], children])
    share = np.array([[1, 1], [.5, .5]], before['particle_mass'].dtype)
    slots, expected = expected_remesh(before, after, source, target, share)
    assert slots[0].any() and slots[1].any() and returned['thermal'] is not None
    assert_array_equal(after['temperature'][slots], expected.target_temperature[slots])
    assert_array_equal(returned['thermal'].target_temperature, expected.target_temperature)
    sim.step()
