"""The ``before`` term ``sph_viscous_heat`` against the operator on the frame the step starts from."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.wiring import sph_viscous_heat, sph_vorticity
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_compression_loss import CONFIG, COMPARED, before_term, same, simulation, state


def test_viscous_heat_before_step():
    def update(fields, dt, solver):
        capacity = np.full(fields['mass'].shape, 1e-3, fields['mass'].dtype)
        result = ops.reference('sph_viscous_heat')(fields['vel'], fields['viscous_pair'], fields['temperature'],
                                                   capacity, dt, fields['valid'], fields['pair'],
                                                   fields['pair_valid'])
        return {'temperature': result['temperature']}

    expected = before_term(state(), update)
    sim = simulation(state(), terms=(ops.Use('sph_viscous_heat', heat_capacity=1e-3),))
    sim.step()
    same(sim, expected)


def test_viscous_heat_sees_the_kick_of_an_earlier_term():
    terms = (ops.Use('sph_vorticity', epsilon=.5, fixed=False), ops.Use('sph_viscous_heat', heat_capacity=1e-3))
    sim = simulation(state(), terms=terms)
    plain = simulation(state())
    solver = plain.solver('sph')
    dt = solver.read('dt')['dt']
    solver.write(vel=sph_vorticity.entry(plain, dt, .5, False)['vel'])
    solver.write(temperature=sph_viscous_heat.entry(plain, dt, 1e-3)['temperature'])
    plain.step()
    sim.step()
    same(sim, solver.read(*COMPARED))


@pytest.mark.parametrize('variant', [dict(viscosity_model='implicit'),
                                     dict(viscosity_model='variable', viscosity_bounds=(0., 1.)),
                                     dict(density='shepard'), dict(density='diffusive', density_diffusivity=.1),
                                     dict(support='particle'), dict(advance='batch')])
def test_viscous_heat_refuses_other_viscous_forces(variant):
    sim = ns.Sim(XML, 2, device='reference')
    terms = (ops.Use('sph_viscous_heat', heat_capacity=1e-3),)
    with pytest.raises(ValueError, match=next(iter(variant))):
        sim.attach(ns.sph.Options(CONFIG, state(), terms=terms, **variant))
