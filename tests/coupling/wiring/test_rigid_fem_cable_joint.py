"""rigid_fem_cable_joint on the joined fem-cable link: one call of the row writes the operator's FEM velocities and
adds its cable and body impulses over the timestep to the cable's bound frame and ``xfrc_applied``; then the Sim
steps."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.coupling.wiring import _rigid
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.coupling.wiring.test_cable_fem_attachment import fem_options
from tests.coupling.wiring.test_cable_pbd_heat import cable_options, cable_sim
from tests.coupling.wiring.test_cloth_cable_coupling import call, controls
from tests.coupling.wiring.test_cloth_pbd_heat import NENV
from tests.coupling.wiring.test_rigid_cloth_cable_joint import INV_INERTIA
from tests.fem.core.test_fem_step_state import _case as fem_case

CONSTANTS = dict(body_id=np.array([1, 1]), local_anchor=np.array([[.1, 0, 0], [0, .1, 0]], np.float32),
                 owner=np.array([0, 1]),
                 weights=np.array([[.25, .25, .25, .25], [.5, .25, .125, .125]], np.float32),
                 cable_node=np.array([1, 3]), body_inv_mass=np.array([0, 1], np.float32), inv_inertia=INV_INERTIA)
USE = ops.Use('rigid_fem_cable_joint', **CONSTANTS)


@pytest.mark.simulator
def test_rigid_fem_cable_joint():
    sim = cable_sim(fem_options(), cable_options(),
                    ns.coupling.Options(ns.coupling.Link('fem', 'cable'), terms=(USE,)))
    fem = sim.solver('fem').read('position', 'velocity', 'inv_mass', 'fixed', 'valid')
    snapshot = sim.solver('cable').committed()
    before = controls(sim)
    xfrc = sim.read('xfrc_applied')['xfrc_applied']
    body = _rigid.start(sim)
    call(sim, USE)
    inverse = before[..., 0].reshape(NENV, -1)
    held = snapshot['fixed'].reshape(NENV, -1) | (snapshot['node_id'].reshape(NENV, -1) < 0) | (inverse <= 0)
    mass, inertia = _rigid.response(body.fixed, CONSTANTS['body_inv_mass'], INV_INERTIA, np.float32)
    mesh, _ = fem_case(NENV)
    dt = np.float32(cases.DT)
    expected = ops.reference('rigid_fem_cable_joint')(
        body.xpos, body.xquat, body.velocity, body.omega, mass, inertia, CONSTANTS['body_id'],
        CONSTANTS['local_anchor'], fem['position'], fem['velocity'],
        np.where(fem['fixed'], 0, fem['inv_mass']).astype(np.float32), mesh.tets, CONSTANTS['owner'],
        CONSTANTS['weights'], snapshot['position'].reshape(NENV, -1, 3), snapshot['velocity'].reshape(NENV, -1, 3),
        np.where(held, 0, inverse).astype(np.float32), CONSTANTS['cable_node'], dt, tet_valid=fem['valid'])
    assert np.any(expected.fem_impulse)
    close(sim.solver('fem').read('velocity')['velocity'], expected.fem_velocity)
    close(controls(sim)[..., 1:4] - before[..., 1:4],
          np.where(held[..., None], 0, expected.cable_impulse / dt).reshape(before[..., 1:4].shape))
    load = np.concatenate((expected.body_impulse, expected.angular_impulse), axis=-1) / dt
    close(sim.read('xfrc_applied')['xfrc_applied'] - xfrc, load)
    close(sim.solver('coupling').read('fem_cable_joint_load')['fem_cable_joint_load'], load)
    sim.step()


def test_bodies_follow_the_model_centre_of_mass_under_a_drawn_com():
    """Under ``ns.randomize.Options(com=...)`` the bodies are given at the model's centre of mass on the body: a Sim
    with a drawn centre of mass and a plain Sim in the same pose see the same anchor points and velocities."""
    from numpy.testing import assert_allclose

    from neuron_sim.coupling.wiring.rigid_fem_cable_joint import _bodies
    from tests.coupling.wiring.test_rigid_drawn_com import _pair

    plain, drawn = _pair()
    constants = (np.array([0, 1], np.float32), np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3)))
    expected, none = _bodies(plain, *constants, np.float32)
    seen, arm = _bodies(drawn, *constants, np.float32)
    assert none is None and arm is not None and np.abs(arm[:, 1]).max() > 1e-3
    for name in ('xpos', 'velocity', 'omega'):
        assert_allclose(getattr(seen, name), getattr(expected, name), atol=1e-5)
    mass, inertia = _rigid.response(np.array([[True, False]] * len(arm)), *constants, np.float32)
    assert_allclose(expected.inv_mass, mass)
    assert_allclose(expected.inv_inertia, inertia)


def test_bodies_take_the_body_records():
    """With body records the inverse masses and world inverse inertias are each environment's records', not the
    constants."""
    from numpy.testing import assert_allclose

    from neuron_sim.coupling.wiring.rigid_fem_cable_joint import _bodies
    from neuron_sim.primitives.vector_math.reference import quat_to_mat
    from neuron_sim.rigid.wiring import term_state
    from tests.coupling.wiring.test_rigid_drawn_com import NENV as COUNT
    from tests.coupling.wiring.test_rigid_drawn_com import _posed

    record = np.zeros((COUNT, 2), np.float32)
    record[:, 1] = 2. * np.arange(1, COUNT + 1)
    sim = _posed((ns.rigid.Options(body_override={'body_mass': record}),))
    constants = (np.array([0, 1], np.float32), np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3)))
    body, _ = _bodies(sim, *constants, np.float32)
    assert_allclose(body.inv_mass[:, 0], 0)
    assert_allclose(body.inv_mass[:, 1], 1 / record[:, 1], rtol=1e-6)
    _, central = term_state.body_tables(sim)
    rotation = quat_to_mat(np.asarray(body.xquat[:, 1], np.float64))
    world = rotation @ np.linalg.inv(np.asarray(central[:, 1], np.float64)) @ rotation.swapaxes(-1, -2)
    assert_allclose(body.inv_inertia[:, 1], world, rtol=1e-5, atol=1e-6)
    assert_allclose(body.inv_inertia[:, 0], 0)
