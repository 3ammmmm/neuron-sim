"""``Options(terms=(ops.Use('mpm_thermal_inlet', ...),))``: thermal inlets fill the free slots after the step."""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _run, _sim, _values
from tests.mpm.wiring.test_mpm_inlet_spawn import SAMPLES, TEMPLATE, layout, record

CURVES = dict(knot_temperature=[[200, 400]], specific_heat=[[2, 2]], reference_temperature=[300],
              reference_enthalpy=[600])
TEMPERATURE = np.array([[300, 310, 0]] * 2, np.float32)


def test_mpm_thermal_inlet_after_term():
    values = _values()
    plain = _run(values)
    enthalpy = values['particle_mass'] * np.float32(600)
    sim = _sim()
    term = ops.Use('mpm_thermal_inlet', mass_rate=(16,), template=TEMPLATE, samples=SAMPLES, inlet_temperature=(350,),
                   arrival_start=(0,), arrival_stop=(10,), **CURVES)
    sim.attach(ns.mpm.Options(state=values, terms=(term,),
                              added={'temperature': TEMPERATURE.copy(), 'enthalpy': enthalpy.copy()}))
    sim.step()
    result = sim.solver('mpm').read()
    particles = record(plain)
    specific = np.zeros_like(enthalpy)
    np.divide(enthalpy, particles.particle_mass, out=specific,
              where=particles.particle_valid & (particles.particle_mass > 0))
    dt = np.full(2, DT, np.float32)
    start = (np.broadcast_to(np.asarray(sim.read('time')['time'], np.float32), (2,)) - dt)[:, None]
    zeros = np.zeros((2, 1), np.float32)
    State, Inlets, Curves = (ops.reference('mpm_thermal_inlet', name) for name in ('State', 'Inlets', 'Curves'))
    flow = ops.reference('mpm_inlet_spawn', 'Inlets')(
        np.full((2, 1), 16, np.float32), record(None, 1, **TEMPLATE), np.broadcast_to(SAMPLES, (2, 1, 2, 3)))
    expected = ops.reference('mpm_thermal_inlet')(
        layout(), State(particles, TEMPERATURE, specific, enthalpy, zeros, zeros, np.zeros((2, 1), np.int64),
                        np.zeros((2, 1), np.int64), np.zeros((2, 1), np.int32)),
        Inlets(flow, np.full((2, 1), 350, np.float32), np.zeros((2, 1), np.int64), zeros - start,
               np.full((2, 1), 10, np.float32) - start),
        dt, Curves(*(np.asarray(value, np.float32) for value in CURVES.values())))
    assert_array_equal(expected.count, [[1], [1]])
    state = expected.state
    assert_array_equal(result['particle_valid'], state.particles.particle_valid)
    assert_array_equal(result['particle_position'], state.particles.particle_position)
    assert_array_equal(result['temperature'], state.particle_temperature)
    assert_array_equal(result['enthalpy'], state.particle_energy)
    assert_array_equal(result['thermal_inlet_remaining_mass'], state.remaining_mass)
    assert_array_equal(result['thermal_inlet_remaining_enthalpy'], state.remaining_enthalpy)
