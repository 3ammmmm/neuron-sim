"""relative_acceleration_view as a query: ``sim.query`` against the operator on the stepped state, with the body
accelerations taken from the step's ``cacc`` (a double pendulum with an accelerometer) or given by the caller."""

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from tests.sensors.wiring.test_imu_specific_force import SCENE, swinging
from tests.sensors.wiring.test_view_material_points import (DEVICES, POINT_FIELDS, assert_same, batch, body_motion,
                                                            model, stepped)


@pytest.mark.parametrize('device', DEVICES)
def test_relative_acceleration_view_query(device):
    """Without ``linacc`` and ``angacc`` the query uses the origin accelerations of the stepped state: the operator
    ``view_material_points`` at each origin plus gravity, and the angular half of ``cacc``."""
    sim = swinging(dtype=np.float32, device=device)
    mjm = mujoco.MjModel.from_xml_string(SCENE)
    rng = np.random.default_rng(1307)
    ref_id, body_id = np.array([-1, 1, 2]), np.array([2, 2, 1])
    ref_point, body_point = (rng.uniform(-.2, .2, (3, 3)).astype(np.float32) for _ in range(2))
    result = sim.query('relative_acceleration_view', ref_id=ref_id, body_id=body_id, ref_point=ref_point,
                       body_point=body_point)
    data = batch(sim, *POINT_FIELDS)
    shape = (data.nenv, mjm.nbody)
    origins = ops.run('view_material_points', model(mjm), data, np.ascontiguousarray(np.broadcast_to(
        np.arange(mjm.nbody), shape)), np.zeros((*shape, 3), np.float32), None, device=device)
    linacc = np.ascontiguousarray(origins.acceleration + mjm.opt.gravity.astype(np.float32), np.float32)
    angacc = np.ascontiguousarray(data.cacc[..., :3])
    linvel, angvel = body_motion(sim, mjm, device)
    expected = ops.run('relative_acceleration_view', data.xpos, sim.read('xquat')['xquat'], linvel, angvel, linacc,
                       angacc, ref_id, body_id, ref_point, body_point, device=device)
    assert_same(result, expected)
    assert np.any(result.linacc != 0) and np.any(result.angacc != 0)


@pytest.mark.parametrize('device', DEVICES)
def test_relative_acceleration_view_given_accelerations(device):
    """Caller accelerations replace the step's, so a model without an acceleration-stage sensor can be used."""
    mjm, sim = stepped(device)
    rng = np.random.default_rng(1307)
    linacc, angacc = (rng.uniform(-1, 1, (3, mjm.nbody, 3)).astype(np.float32) for _ in range(2))
    ref_id, body_id = np.array([-1, 1, 5]), np.array([2, 3, 1])
    ref_point, body_point = (rng.uniform(-.2, .2, (3, 3)).astype(np.float32) for _ in range(2))
    result = sim.query('relative_acceleration_view', linacc=linacc, angacc=angacc, ref_id=ref_id, body_id=body_id,
                       ref_point=ref_point, body_point=body_point)
    state = sim.read('xpos', 'xquat')
    linvel, angvel = body_motion(sim, mjm, device)
    expected = ops.run('relative_acceleration_view', state['xpos'], state['xquat'], linvel, angvel, linacc, angacc,
                       ref_id, body_id, ref_point, body_point, device=device)
    assert_same(result, expected)
    assert np.any(result.linacc != 0)


def test_relative_acceleration_view_needs_the_acceleration_stage():
    _, sim = stepped('reference')
    with pytest.raises(ValueError, match='accelerometer'):
        sim.query('relative_acceleration_view', ref_id=-1, body_id=1)
