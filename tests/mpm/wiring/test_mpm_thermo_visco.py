"""``Options(stress=ops.Use('mpm_thermo_visco', ...))`` in place of the elastic stress."""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _active, _run, _sim, _values

TABLES = dict(branch_modulus=[[.5, .25]], relaxation_time=[[.25, 1]], temperature_knots=[[250, 350]],
              shift_factors=[[2, .5]])
THERMAL = dict(reference_temperature=290, expansion_coefficient=[1e-3, 2e-3, 0])
TEMPERATURE = np.array([[300, 320, 300]] * 2, np.float32)


def test_mpm_thermo_visco_stage():
    values = _values()
    result = _run(values, stress=ops.Use('mpm_thermo_visco', **TABLES, **THERMAL),
                  added={'temperature': TEMPERATURE.copy()})
    rows = [np.broadcast_to(np.asarray(TABLES[name]), (6, 2)) for name in TABLES]
    expected = ops.reference('mpm_thermo_visco')(
        values['deformation_gradient'], np.zeros((2, 3, 2, 3, 3), np.float32), values['reference_volume'],
        np.arange(6).reshape(2, 3), values['lame_lambda'].ravel(), values['shear_modulus'].ravel(), rows[0], rows[1],
        TEMPERATURE, rows[2], rows[3], DT, result['node_index'], result['weight_gradient'], _active(result),
        result['neighbor_valid'], 290, [1e-3, 2e-3, 0], np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3, 3)),
        reduced_time=np.zeros((2, 3), np.float32), nnode=result['grid_mass'].shape[1])
    assert np.any(expected.internal_strain != 0)
    assert_array_equal(result['grid_force'], expected.grid_force)
    assert_array_equal(result['tau'], expected.kirchhoff)
    assert_array_equal(result['slot_force'], expected.slot_force)
    assert_array_equal(result['material_valid'], expected.valid)
    assert_array_equal(result['branch_strain'], expected.internal_strain)
    assert_array_equal(result['reduced_time'], expected.reduced_time)


def test_mpm_thermo_visco_history_restored_on_reset():
    sim = _sim()
    sim.attach(ns.mpm.Options(state=_values(), stress=ops.Use('mpm_thermo_visco', **TABLES, **THERMAL),
                              added={'temperature': TEMPERATURE.copy()}))
    sim.step()
    solver = sim.solver('mpm')
    assert np.any(solver.read('reduced_time')['reduced_time'] != 0)
    solver.reset([0])
    history = solver.read('branch_strain', 'reduced_time')
    assert not history['branch_strain'][0].any() and not history['reduced_time'][0].any()
    assert np.any(history['reduced_time'][1] != 0)
