"""The ``before`` term ``sph_thermal_buoyancy`` against the operator on the state the step starts from."""

import numpy as np

from neuron_sim import ops
from tests.sph.wiring.test_sph_compression_loss import before_term, same, simulation, state

GRAVITY = np.array([0., 0., -9.81])


def test_thermal_buoyancy_before_step():
    def update(fields, dt, solver):
        params = fields['material_params']
        result = ops.reference('sph_thermal_buoyancy')(
            fields['pos'], fields['vel'], fields['mass'], fields['valid'], fields['temperature'], 300.,
            params[..., 0], 2e-3, GRAVITY, np.zeros_like(fields['pos']), dt)
        return {'vel': result['vel']}

    expected = before_term(state(), update)
    term = ops.Use('sph_thermal_buoyancy', reference_temperature=300., thermal_expansion=2e-3, gravity=GRAVITY)
    sim = simulation(state(), terms=(term,))
    sim.step()
    same(sim, expected)
