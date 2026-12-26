"""Temperature along a resample lineage: the glue that the resampling tools call, against the operator.

``thermal_sim``, ``CURVE_KEYWORDS`` and ``expected_remesh`` are also used by the resampling tool tests,
which reach ``mpm_thermal_remesh`` through ``sim.tool`` with ``temperature`` attached.
"""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.mpm.wiring import mpm_thermal_remesh
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim

CURVES = (np.array([[200., 600.]]), np.array([[1., 2.]]), np.array([300.]), np.array([0.]))
CURVE_KEYWORDS = dict(zip(mpm_thermal_remesh.CURVE, CURVES, strict=False))
TEMPERATURE = np.array([[350, 400, 300]] * 2, np.float32)
HEAT = ops.Use('mpm_heat_transfer', specific_heat=2, conductance=.5, boundary_power=0, fixed=False,
               fixed_temperature=0)


def thermal_sim():
    """A reference Sim with the ``scene_sim`` frame and ``temperature`` attached through the heat term."""
    sim, _ = scene_sim(terms=(HEAT,), added={'temperature': TEMPERATURE.copy()})
    return sim


def expected_remesh(before, after, source_slot, target_slot, share):
    """``(target, result)``: the operator on ``(env, edge)`` slot edges between the frames ``before`` and
    ``after`` (material 0), and the mask of the target slots."""
    mass = before['particle_mass']
    env = np.arange(len(mass))[:, None]
    live = (share > 0) & (source_slot >= 0) & (target_slot >= 0)
    source_id = np.where(before['particle_valid'] & (before['particle_id'] >= 0), before['particle_id'], -1)
    target = np.zeros(after['particle_valid'].shape, bool)
    target[np.nonzero(live)[0], target_slot[live]] = True
    target &= after['particle_valid'] & (after['particle_id'] >= 0)
    target_id = np.where(target, after['particle_id'], -1)
    material = np.zeros(mass.shape, np.int32)
    result = ops.reference('mpm_thermal_remesh')(
        source_id, material, np.where(source_id >= 0, mass, 0).astype(mass.dtype), before['temperature'],
        target_id, material, np.where(target, after['particle_mass'], 0).astype(mass.dtype),
        np.where(live, source_id[env, np.maximum(source_slot, 0)], -1),
        np.where(live, target_id[env, np.maximum(target_slot, 0)], -1), np.where(live, share, 0).astype(mass.dtype),
        *(np.asarray(curve, mass.dtype) for curve in CURVES))
    return target, result


def test_split_carries_temperature():
    before = {'particle_id': np.array([[5, 7, -1]], np.int32), 'particle_mass': np.array([[2., 1., 0.]]),
              'particle_valid': np.array([[True, True, False]]), 'temperature': np.array([[350., 400., 0.]])}
    after = {'particle_id': np.array([[8, 7, 9]], np.int32), 'particle_mass': np.array([[1., 1., 1.]]),
             'particle_valid': np.array([[True, True, True]]), 'temperature': np.array([[350., 400., 350.]])}
    material = np.zeros((1, 3), np.int32)
    source, target, share = mpm_thermal_remesh.edges(np.array([[0, 0]]), np.array([[0, 2]]), np.array([[.5, .5]]))
    temperature, result = mpm_thermal_remesh.carry(before, after, material, material, source, target, share, CURVES)
    expected = ops.reference('mpm_thermal_remesh')(
        np.array([[5, 7, -1]], np.int32), material, before['particle_mass'], before['temperature'],
        np.array([[8, -1, 9]], np.int32), material, np.array([[1., 0., 1.]]), np.array([[5, 5]], np.int32),
        np.array([[8, 9]], np.int32), np.array([[.5, .5]]), *CURVES)
    assert_array_equal(result.target_temperature, expected.target_temperature)
    assert_array_equal(temperature[:, [0, 2]], expected.target_temperature[:, [0, 2]])
    assert_array_equal(temperature[:, 1], [400.])
    assert_array_equal(result.moved_enthalpy, expected.moved_enthalpy)
