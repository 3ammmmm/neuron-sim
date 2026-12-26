"""sph_cloth_cable_step on the joined sph-cloth and cloth-cable links: after one step, one call of the row replaces
the SPH velocities and adds the operator's node forces to the cloth's applied force and to the external force of
the cable's bound frame; then the Sim steps."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.core.test_step_cable_behaviour import XML
from tests.cable.wiring.test_cable_buoyancy import close
from tests.coupling.wiring.test_cable_pbd_heat import cable_options
from tests.coupling.wiring.test_cloth_cable_coupling import USE as LINKS
from tests.coupling.wiring.test_cloth_cable_coupling import call, controls, loads
from tests.coupling.wiring.test_cloth_pbd_heat import NENV, ZERO_LOAD
from tests.coupling.wiring.test_sph_cloth_pressure import BOUNDARY, SAMPLES, joined

SPRINGS = dict(bindings=LINKS.options()['bindings'], weights=LINKS.options()['weights'], coordinate=np.float32(.5),
               stiffness=4., damping=.5)
USE = ops.Use('sph_cloth_cable_step', **SAMPLES, **BOUNDARY, **SPRINGS)


@pytest.mark.simulator
def test_sph_cloth_cable_step():
    sim = joined(USE, cloth=(ZERO_LOAD,), xml=XML, device='sim', dt=cases.DT,
                 links=(('sph', 'cloth'), ('cloth', 'cable')), more=(cable_options(),))
    sim.step()
    fluid = sim.solver('sph').read('pos', 'vel', 'mass', 'density', 'valid')
    cloth = sim.solver('cloth').read('position', 'velocity', 'mass', 'fixed', 'count')
    snapshot = sim.solver('cable').committed()
    inverse = controls(sim)[..., 0].reshape(NENV, -1)
    applied, external = loads(sim)
    call(sim, USE)
    present = np.arange(cloth['position'].shape[1]) < cloth['count'].reshape(-1, 1)
    cloth_fixed = cloth['fixed'] | ~present | (cloth['mass'] <= 0)
    cable_fixed = (snapshot['fixed'].reshape(NENV, -1) | (snapshot['node_id'].reshape(NENV, -1) < 0)
                   | (inverse <= 0))
    expected = ops.reference('sph_cloth_cable_step')(
        fluid['pos'], fluid['vel'], fluid['mass'], fluid['density'], fluid['valid'], cloth['position'],
        cloth['velocity'], np.where(cloth_fixed, 0, cloth['mass']).astype(np.float32), cloth_fixed,
        dt=np.float32(cases.DT), cable_pos=snapshot['position'].reshape(NENV, -1, 3),
        cable_vel=snapshot['velocity'].reshape(NENV, -1, 3),
        cable_mass=np.where(cable_fixed, 0, 1 / np.where(cable_fixed, 1, inverse)).astype(np.float32),
        cable_fixed=cable_fixed, **SAMPLES, **BOUNDARY, **SPRINGS)
    cloth_force = np.where(cloth_fixed[..., None], 0, expected['node_force'])
    assert np.any(cloth_force)
    close(sim.solver('sph').read('vel')['vel'], expected['vel'])
    after, moved = loads(sim)
    close(after - applied, cloth_force)
    close(moved - external, np.where(cable_fixed[..., None], 0, expected['cable_force']).reshape(external.shape))
    sim.step()
