"""Cell resampling as an MPM tool, against the operator on the attached frame.

``frame_particles``, ``assert_particles`` and ``uniform`` are also used by the other resampling tests.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.core.test_mpm_step_entry import ORIGIN, SPACING
from tests.mpm.wiring.test_mpm_thermal_remesh import CURVE_KEYWORDS, expected_remesh, thermal_sim
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim

FIELDS = (('particle_position', 'particle_position'), ('particle_velocity', 'particle_velocity'),
          ('particle_mass', 'particle_mass'), ('reference_volume', 'volume'), ('particle_valid', 'particle_valid'),
          ('deformation_gradient', 'deformation_gradient'), ('affine', 'affine'))
REQUEST = dict(cell=[[[0, 0, 0]], [[0, 0, 0]]], material=[[0], [0]], count=[[1], [1]],
               target_slot=[[[0]], [[0]]], target_position=[[[[.25, .2, .2]]], [[[.25, .2, .2]]]],
               candidate=[[[[0, 1]]], [[[0, -1]]]])


def frame_particles(frame):
    """The operators' ``Particles`` of a frame read from the MPM solver (material 0, one empty history column)."""
    Particles = ops.reference('mpm_cell_resample', 'Particles')
    mass = frame['particle_mass']
    return Particles(frame['particle_position'], frame['particle_velocity'], mass, frame['reference_volume'],
                     np.zeros(mass.shape, np.int32), frame['particle_valid'], frame['deformation_gradient'],
                     frame['affine'], np.zeros((*mass.shape, 1), mass.dtype))


def assert_particles(frame, particles):
    for name, field in FIELDS:
        assert_array_equal(frame[name], getattr(particles, field))


def uniform(sim):
    """Give every particle the same deformation gradient and the same history, so that merges are allowed."""
    frame = sim.solver('mpm').read()
    values = {'deformation_gradient': np.broadcast_to(np.eye(3, dtype=frame['affine'].dtype),
                                                      frame['deformation_gradient'].shape).copy()}
    for name in ('volume_ratio', 'plastic_ratio', 'lame_lambda', 'shear_modulus'):
        values[name] = np.ones_like(frame[name])
    for name in ('bulk_modulus', 'viscosity'):
        values[name] = np.zeros_like(frame[name])
    sim.solver('mpm').write(**values)


def request(dtype, **arrays):
    return {name: np.asarray(value, dtype if name in ('target_position', 'fraction', 'offset', 'target_weight')
                             else np.int64) for name, value in arrays.items()}


def test_tool_matches_operator():
    sim, _ = scene_sim()
    before = sim.solver('mpm').read()
    returned = sim.tool('mpm_cell_resample', **REQUEST)
    after = sim.solver('mpm').read()
    arrays = request(before['particle_mass'].dtype, **REQUEST)
    expected = ops.reference('mpm_cell_resample')(frame_particles(before), *arrays.values(), origin=ORIGIN,
                                                  spacing=SPACING)
    assert not expected.unhandled.any()
    assert_particles(after, expected.particles)
    assert_array_equal(returned['resample'].source_weight, expected.source_weight)
    assert_array_equal(after['particle_id'], [[41, -1, -1], [41, 19, -1]])
    assert returned['thermal'] is None
    sim.step()


def test_tool_carries_attached_temperature():
    sim = thermal_sim()
    before = sim.solver('mpm').read()
    returned = sim.tool('mpm_cell_resample', **REQUEST, **CURVE_KEYWORDS)
    after = sim.solver('mpm').read()
    nenv = len(before['particle_mass'])
    candidate = np.asarray(REQUEST['candidate']).reshape(nenv, -1)
    target_slot = np.broadcast_to(np.asarray(REQUEST['target_slot'])[..., None],
                                  returned['resample'].source_weight.shape).reshape(nenv, -1)
    share = returned['resample'].source_weight.reshape(nenv, -1)
    target, expected = expected_remesh(before, after, candidate, target_slot, share)
    assert target.any() and returned['thermal'] is not None
    assert_array_equal(after['temperature'][target], expected.target_temperature[target])
    assert_array_equal(after['temperature'][1, 1], before['temperature'][1, 1])
    assert_array_equal(returned['thermal'].target_temperature, expected.target_temperature)
    sim.step()


def test_temperature_without_curves_refused():
    with pytest.raises(ValueError, match='material curves'):
        thermal_sim().tool('mpm_cell_resample', **REQUEST)


def test_curves_without_temperature_refused():
    sim, _ = scene_sim()
    with pytest.raises(ValueError, match='no temperature is attached'):
        sim.tool('mpm_cell_resample', **REQUEST, knot_temperature=[[200, 600]])


def test_fiber_frame_refused():
    sim, _ = scene_sim(fiber=True)
    with pytest.raises(NotImplementedError, match='fiber'):
        sim.tool('mpm_cell_resample', **REQUEST)
