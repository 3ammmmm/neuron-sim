"""sph_cable_load on the joined sph-cable link: after one step, one call of the row changes the SPH velocities by
the particle forces over the timestep and adds the cable node forces to the cable's bound frame; then the Sim
steps."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.coupling.deformable.sph_cable_load.static import Samples
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.coupling.wiring.test_cloth_cable_coupling import call, controls
from tests.coupling.wiring.test_sph_cable_exchange import EDGES, cable_side, joined

QUADRATURE = dict(edges=EDGES, cuts=np.array([0., .5, 1.]), radius=.25)
PHYSICS = dict(smoothing_length=10., reference_density=1000., pressure_coefficient=2., viscosity=.125)
USE = ops.Use('sph_cable_load', **QUADRATURE, **PHYSICS)


@pytest.mark.simulator
def test_sph_cable_load():
    sim = joined(USE)
    sim.step()
    fluid = sim.solver('sph').read('pos', 'vel', 'mass', 'density', 'valid')
    position, velocity, inverse, live, held = cable_side(sim)
    before = controls(sim)
    call(sim, USE)
    expected = ops.reference('sph_cable_load')(
        Samples(**QUADRATURE), fluid['pos'], fluid['vel'], fluid['mass'], fluid['density'], fluid['valid'], position,
        velocity, inverse, live, True, True, held, **PHYSICS)
    assert np.any(expected.particle_force)
    moving = fluid['valid'] & (fluid['mass'] > 0)
    scale = np.where(moving, np.float32(cases.DT) / np.where(moving, fluid['mass'], 1), 0)
    close(sim.solver('sph').read('vel')['vel'], fluid['vel'] + scale[..., None] * expected.particle_force)
    close(controls(sim)[..., 1:4] - before[..., 1:4],
          np.where(held[..., None], 0, expected.node_force).reshape(before[..., 1:4].shape))
    sim.step()
