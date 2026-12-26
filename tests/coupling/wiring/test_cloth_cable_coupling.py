"""cloth_cable_coupling on the joined cloth-cable link: one call of the row adds the operator's node forces to the
cloth's applied force and to the external force of the cable's bound frame; then the Sim steps.

``loads`` and ``call`` are shared with the other before-terms of joined links with the cable.
"""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import attach
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.coupling.wiring.test_cloth_cable_heat import CONSTANTS as HEAT
from tests.coupling.wiring.test_cloth_cable_heat import joined
from tests.coupling.wiring.test_cloth_pbd_heat import NENV, ZERO_LOAD

USE = ops.Use('cloth_cable_coupling', bindings=HEAT['bindings'], weights=HEAT['weights'], coordinate=np.float32(.5),
              stiffness=4., damping=.5)


def controls(sim):
    """The cable controls of the bound frame (column 0 inverse mass, 1:4 external force)."""
    return getattr(sim._data, attach.field(sim, 'cable', 'controls')).copy()


def loads(sim):
    """The cloth's applied force and the external force of the cable's bound frame."""
    return sim.solver('cloth').read('cloth_applied_force')['cloth_applied_force'], controls(sim)[..., 1:4]


def call(sim, use):
    """Run the coupling row of ``use`` once on ``sim`` and return its result."""
    from neuron_sim.coupling.solver import OPERATORS

    return attach.call(sim, 'coupling', use.name, OPERATORS[use.name], use.options())


@pytest.mark.simulator
def test_cloth_cable_coupling():
    sim = joined(USE, cloth=(ZERO_LOAD,))
    cloth = sim.solver('cloth').read('position', 'velocity', 'mass', 'fixed', 'count')
    snapshot = sim.solver('cable').committed()
    inverse = controls(sim)[..., 0].reshape(NENV, -1)
    applied, external = loads(sim)
    call(sim, USE)
    present = np.arange(cloth['position'].shape[1]) < cloth['count'].reshape(-1, 1)
    cloth_fixed = cloth['fixed'] | ~present | (cloth['mass'] <= 0)
    cable_fixed = (snapshot['fixed'].reshape(NENV, -1) | (snapshot['node_id'].reshape(NENV, -1) < 0)
                   | (inverse <= 0))
    expected = ops.reference('cloth_cable_coupling')(
        cloth['position'], cloth['velocity'], snapshot['position'].reshape(NENV, -1, 3),
        snapshot['velocity'].reshape(NENV, -1, 3), HEAT['bindings'], HEAT['weights'], .5, 4., .5,
        np.where(cloth_fixed, 0, cloth['mass']).astype(np.float32),
        np.where(cable_fixed, 0, 1 / np.where(cable_fixed, 1, inverse)).astype(np.float32), np.float32(cases.DT),
        cloth_fixed=cloth_fixed, cable_fixed=cable_fixed)
    cloth_force = np.where(cloth_fixed[..., None], 0, expected.cloth.node_force)
    assert np.any(cloth_force)
    after, moved = loads(sim)
    close(after - applied, cloth_force)
    close(moved - external, np.where(cable_fixed[..., None], 0, expected.cable.node_force).reshape(external.shape))
    sim.step()
