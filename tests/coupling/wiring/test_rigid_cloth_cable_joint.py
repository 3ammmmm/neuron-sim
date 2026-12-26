"""rigid_cloth_cable_joint on the joined cloth-cable link: one call of the row adds the operator's impulses over the
timestep to the cloth's applied force, the cable's bound frame and ``xfrc_applied``; then the Sim steps."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.coupling.wiring import _rigid
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.coupling.wiring.test_cloth_cable_coupling import call, controls, loads
from tests.coupling.wiring.test_cloth_cable_heat import joined
from tests.coupling.wiring.test_cloth_pbd_heat import NENV, ZERO_LOAD
from tests.coupling.wiring.test_rigid_cloth_cable_heat import BINDINGS

INV_INERTIA = np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3)).copy()
USE = ops.Use('rigid_cloth_cable_joint', bindings=BINDINGS, local_anchor=np.array([.1, 0, 0], np.float32),
              weights=np.array([.25, .25, .5], np.float32), coordinate=np.float32(.5),
              body_inv_mass=np.array([0, 1], np.float32), inv_inertia=INV_INERTIA, iterations=2)


@pytest.mark.simulator
def test_rigid_cloth_cable_joint():
    sim = joined(USE, cloth=(ZERO_LOAD,))
    cloth = sim.solver('cloth').read('position', 'velocity', 'mass', 'fixed', 'count')
    snapshot = sim.solver('cable').committed()
    inverse = controls(sim)[..., 0].reshape(NENV, -1)
    applied, external = loads(sim)
    xfrc = sim.read('xfrc_applied')['xfrc_applied']
    body = _rigid.start(sim)
    call(sim, USE)
    present = np.arange(cloth['position'].shape[1]) < cloth['count'].reshape(-1, 1)
    cloth_fixed = cloth['fixed'] | ~present | (cloth['mass'] <= 0)
    cable_fixed = (snapshot['fixed'].reshape(NENV, -1) | (snapshot['node_id'].reshape(NENV, -1) < 0)
                   | (inverse <= 0))
    mass, inertia = _rigid.response(body.fixed, USE.options()['body_inv_mass'], INV_INERTIA, np.float32)
    expected = ops.reference('rigid_cloth_cable_joint')(
        body.velocity, body.omega, body.xquat, mass, inertia, cloth['velocity'],
        np.where(cloth_fixed, 0, 1 / np.where(cloth_fixed, 1, cloth['mass'])).astype(np.float32),
        snapshot['velocity'].reshape(NENV, -1, 3), np.where(cable_fixed, 0, inverse).astype(np.float32), BINDINGS,
        np.array([.1, 0, 0], np.float32), np.array([.25, .25, .5], np.float32), np.float32(.5), iterations=2)
    dt = np.float32(cases.DT)
    assert np.any(expected.body_impulse)
    after, moved = loads(sim)
    close(after - applied, np.where(cloth_fixed[..., None], 0, expected.cloth_impulse / dt))
    close(moved - external,
          np.where(cable_fixed[..., None], 0, expected.cable_impulse / dt).reshape(external.shape))
    load = np.concatenate((expected.body_impulse, expected.angular_impulse), axis=-1) / dt
    close(sim.read('xfrc_applied')['xfrc_applied'] - xfrc, load)
    close(sim.solver('coupling').read('cloth_cable_joint_load')['cloth_cable_joint_load'], load)
    sim.step()


@pytest.mark.simulator
def test_rigid_cloth_cable_joint_takes_the_body_records():
    """Next to body records the term moves the bodies with each environment's record mass and inertia, as
    rigid_fem_cable_joint does, and not with the constants given for the model."""
    import neuron_sim as ns
    from neuron_sim.coupling.wiring import rigid_fem_cable_joint
    from tests.coupling.wiring.test_cable_pbd_heat import cable_options, cable_sim
    from tests.coupling.wiring.test_cloth_pbd_heat import cloth_options

    plain = joined(USE, cloth=(ZERO_LOAD,))
    record = np.tile(np.asarray(plain._model.body_mass, np.float32) * 4, (NENV, 1))
    sim = cable_sim(ns.rigid.Options(body_override={'body_mass': record}), cloth_options(ZERO_LOAD, dt=cases.DT),
                    cable_options(), ns.coupling.Options(ns.coupling.Link('cloth', 'cable'), terms=(USE,)))
    constants = USE.options()
    body, arm = rigid_fem_cable_joint._bodies(sim, constants['body_inv_mass'], INV_INERTIA, np.dtype(np.float32))
    assert arm is not None
    moving = body.inv_mass > 0
    assert moving.any()
    np.testing.assert_allclose(body.inv_mass[moving], 1 / record[moving], rtol=1e-6)
    cloth = sim.solver('cloth').read('velocity', 'mass', 'fixed', 'count')
    snapshot = sim.solver('cable').committed()
    inverse = controls(sim)[..., 0].reshape(NENV, -1)
    xfrc = sim.read('xfrc_applied')['xfrc_applied']
    call(sim, USE)
    present = np.arange(cloth['velocity'].shape[1]) < cloth['count'].reshape(-1, 1)
    cloth_fixed = cloth['fixed'] | ~present | (cloth['mass'] <= 0)
    cable_fixed = (snapshot['fixed'].reshape(NENV, -1) | (snapshot['node_id'].reshape(NENV, -1) < 0)
                   | (inverse <= 0))
    expected = ops.reference('rigid_cloth_cable_joint')(
        body.velocity, body.omega, body.xquat, body.inv_mass, body.inv_inertia, cloth['velocity'],
        np.where(cloth_fixed, 0, 1 / np.where(cloth_fixed, 1, cloth['mass'])).astype(np.float32),
        snapshot['velocity'].reshape(NENV, -1, 3), np.where(cable_fixed, 0, inverse).astype(np.float32), BINDINGS,
        constants['local_anchor'], constants['weights'], constants['coordinate'], iterations=2)
    dt = np.float32(cases.DT)
    angular = expected.angular_impulse + np.cross(arm, expected.body_impulse)
    load = np.concatenate((expected.body_impulse, angular), axis=-1) / dt
    close(sim.read('xfrc_applied')['xfrc_applied'] - xfrc, load)
