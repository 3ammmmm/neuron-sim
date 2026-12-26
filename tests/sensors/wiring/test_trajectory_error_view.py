"""trajectory_error_view as a query: two ``sim.query`` samples against the operator on a stepped free body."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.sensors.wiring.test_view_material_points import DEVICES, assert_same, body_motion, stepped

BODY = 5  # free2


@pytest.mark.parametrize('device', DEVICES)
def test_trajectory_error_view_query(device):
    mjm, sim = stepped(device)
    rng = np.random.default_rng(1311)
    target_xpos = rng.uniform(-1, 1, (3, 3)).astype(np.float32)
    target_xquat = rng.normal(size=(3, 4)).astype(np.float32)
    target_xquat /= np.linalg.norm(target_xquat, axis=1, keepdims=True)
    target_velocity = rng.uniform(-1, 1, (3, 6)).astype(np.float32)
    targets = dict(target_xpos=target_xpos, target_xquat=target_xquat, target_velocity=target_velocity)
    dt = np.full(3, mjm.opt.timestep, np.float32)
    rows = np.arange(3)
    state = None
    for _ in range(2):
        result = sim.query('trajectory_error_view', body_id=BODY, state=state, **targets)
        pose = sim.read('xpos', 'xquat')
        linvel, angvel = body_motion(sim, mjm, device)
        velocity = np.concatenate((linvel[:, BODY], angvel[:, BODY]), axis=-1)
        expected = ops.run('trajectory_error_view', pose['xpos'][rows, BODY], pose['xquat'][rows, BODY], velocity,
                           target_xpos, target_xquat, target_velocity, dt, np.ones(3, bool), state=state,
                           device=device)
        assert_same(result, expected)
        state = result.state
        sim.step(2)
    assert np.all(result.rms > 0)
