"""fem_cable_coupling on the joined fem-cable link: one call of the row writes the operator's FEM velocities and
adds its cable node forces to the cable's bound frame; then the Sim steps."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.coupling.wiring.test_cable_fem_attachment import fem_options
from tests.coupling.wiring.test_cable_pbd_heat import cable_options, cable_sim
from tests.coupling.wiring.test_cloth_cable_coupling import call, controls
from tests.coupling.wiring.test_cloth_pbd_heat import NENV
from tests.fem.core.test_fem_step_state import _case as fem_case

USE = ops.Use('fem_cable_coupling', owner=np.array([0, 1]),
              weights=np.array([[.25, .25, .25, .25], [.5, .25, .125, .125]], np.float32),
              cable_node=np.array([1, 3]), rest_length=0., stiffness=2., damping=.5)


@pytest.mark.simulator
def test_fem_cable_coupling():
    sim = cable_sim(fem_options(), cable_options(),
                    ns.coupling.Options(ns.coupling.Link('fem', 'cable'), terms=(USE,)))
    fem = sim.solver('fem').read('position', 'velocity', 'inv_mass', 'fixed')
    snapshot = sim.solver('cable').committed()
    before = controls(sim)
    call(sim, USE)
    inverse = before[..., 0].reshape(NENV, -1)
    held = snapshot['fixed'].reshape(NENV, -1) | (snapshot['node_id'].reshape(NENV, -1) < 0) | (inverse <= 0)
    mesh, _ = fem_case(NENV)
    constants = USE.options()
    expected = ops.reference('fem_cable_coupling')(
        mesh.tets, constants['owner'], constants['weights'], constants['cable_node'], 0., 2., .5, fem['position'],
        fem['velocity'], fem['inv_mass'], fem['fixed'], snapshot['position'].reshape(NENV, -1, 3),
        snapshot['velocity'].reshape(NENV, -1, 3), np.where(held, 0, inverse).astype(np.float32), held,
        np.float32(cases.DT))
    assert np.any(expected.cable_force)
    close(sim.solver('fem').read('velocity')['velocity'], expected.fem_velocity)
    close(controls(sim)[..., 1:4] - before[..., 1:4],
          np.where(held[..., None], 0, expected.cable_force).reshape(before[..., 1:4].shape))
    sim.step()
