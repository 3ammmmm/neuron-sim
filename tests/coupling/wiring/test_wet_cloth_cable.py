"""wet_cloth_cable on the joined cloth-cable link: one call of the row adds the operator's seam forces to the
cloth's applied force and its cable node forces to the external force of the cable's bound frame; then the Sim
steps."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cloth.wiring import case
from tests.coupling.wiring.test_cloth_cable_coupling import call, loads
from tests.coupling.wiring.test_cloth_cable_heat import joined
from tests.coupling.wiring.test_cloth_pbd_heat import NENV, ZERO_LOAD

FACES = np.array([[0, 1, 2], [1, 0, 3]])
CONSTANTS = dict(reference=case.PANEL_UV, faces=FACES, bindings=np.array([[0, 0, 1, 1, 2], [1, 0, 2, 3, 4]]),
                 moisture=np.float32(.25), alpha_warp=.1, alpha_weft=.05, warp=10., weft=8., shear=2.,
                 cloth_interval=np.array([0, 1], np.float32), cable_interval=np.array([0, 1], np.float32),
                 stiffness=4., damping=.5)
USE = ops.Use('wet_cloth_cable', **CONSTANTS)


@pytest.mark.simulator
def test_wet_cloth_cable():
    sim = joined(USE, cloth=(ZERO_LOAD,))
    cloth = sim.solver('cloth').read('position', 'velocity', 'fixed', 'count')
    snapshot = sim.solver('cable').committed()
    applied, external = loads(sim)
    call(sim, USE)
    present = np.arange(cloth['position'].shape[1]) < cloth['count'].reshape(-1, 1)
    cloth_fixed = cloth['fixed'] | ~present
    cable_fixed = snapshot['fixed'].reshape(NENV, -1) | (snapshot['node_id'].reshape(NENV, -1) < 0)
    expected = ops.reference('wet_cloth_cable')(
        case.PANEL_UV, FACES, CONSTANTS['bindings'], cloth['position'], cloth['velocity'],
        snapshot['position'].reshape(NENV, -1, 3), snapshot['velocity'].reshape(NENV, -1, 3),
        np.full((NENV, len(FACES)), .25, np.float32), .1, .05, 10., 8., 2., CONSTANTS['cloth_interval'],
        CONSTANTS['cable_interval'], 4., .5)
    cloth_force = np.where(cloth_fixed[..., None], 0, expected.cloth_attachment)
    assert np.any(cloth_force)
    after, moved = loads(sim)
    close(after - applied, cloth_force)
    close(moved - external, np.where(cable_fixed[..., None], 0, expected.cable_force).reshape(external.shape))
    sim.step()
