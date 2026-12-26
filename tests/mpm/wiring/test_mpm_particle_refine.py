"""Particle refinement as an MPM tool, against the operator on the attached frame."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_mpm_cell_resample import assert_particles, frame_particles, request
from tests.mpm.wiring.test_mpm_thermal_remesh import CURVE_KEYWORDS, expected_remesh, thermal_sim
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim

REQUEST = dict(parent_slot=[[0], [0]], count=[[2], [2]], fraction=[[[.5, .5]], [[.25, .75]]],
               offset=[[[[-.0625, 0, 0], [.0625, 0, 0]]], [[[0, -.0625, 0], [0, .0625, 0]]]])


def test_tool_matches_operator():
    sim, _ = scene_sim()
    before = sim.solver('mpm').read()
    returned = sim.tool('mpm_particle_refine', **REQUEST)
    after = sim.solver('mpm').read()
    expected = ops.reference('mpm_particle_refine')(
        frame_particles(before), *request(before['particle_mass'].dtype, **REQUEST).values())
    assert not expected.unhandled.any()
    assert_particles(after, expected.particles)
    assert_array_equal(returned['resample'].child_slot, expected.child_slot)
    assert_array_equal(after['particle_id'], [[41, 19, 42], [41, 19, 42]])
    assert returned['thermal'] is None
    sim.step()


def test_tool_carries_attached_temperature():
    sim = thermal_sim()
    before = sim.solver('mpm').read()
    returned = sim.tool('mpm_particle_refine', **REQUEST, **CURVE_KEYWORDS)
    after = sim.solver('mpm').read()
    nenv = len(before['particle_mass'])
    children = returned['resample'].child_slot
    assert (children >= 0).all() and returned['thermal'] is not None
    fraction = np.asarray(REQUEST['fraction'], before['particle_mass'].dtype)
    share = fraction / fraction.sum(axis=-1, keepdims=True)
    parent = np.broadcast_to(np.asarray(REQUEST['parent_slot'])[..., None], children.shape)
    target, expected = expected_remesh(before, after, parent.reshape(nenv, -1), children.reshape(nenv, -1),
                                       share.reshape(nenv, -1))
    assert target.any()
    assert_array_equal(after['temperature'][target], expected.target_temperature[target])
    assert_array_equal(returned['thermal'].target_temperature, expected.target_temperature)
    sim.step()
