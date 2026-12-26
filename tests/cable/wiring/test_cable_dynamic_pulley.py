"""A pulley switched on as a cable term: before the step the rotor carrying both ends of the cable advances, and
the span tensions reach the external force of the bound frame on the two end nodes."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import COUNT, close
from tests.cable.wiring.test_cable_end_buffer import loaded
from tests.cable.wiring.test_cable_heat import heated
from tests.cable.wiring.test_cable_twist import added

PULLEY = dict(ends=((0, 0), (0, 1)), center=(1.5, 1, 3), center_velocity=(0, 0, 0),
              guide_offset=((-0.25, 0, 0), (0.25, 0, 0)), radius=0.25, inertia=0.5, drive_torque=0.125,
              min_length=0, max_length=None)


@pytest.mark.simulator
@pytest.mark.parametrize('lower', [0, None], ids=['bounded', 'unbounded'])
def test_dynamic_pulley_term(lower):
    """``min_length=None`` is the bound 0."""
    length = np.broadcast_to(np.float32([3.0, 2.0]), (COUNT, 2)).copy()
    sim, target, _ = heated(ops.Use('cable_dynamic_pulley', **(PULLEY | {'min_length': lower})),
                            state={'cable_pulley_length': length})
    bound = sim._data.controls.copy()
    state = added(sim, 'cable_pulley_angle', 'cable_pulley_speed', 'cable_pulley_length')
    envs, tips = [], []
    for env in range(COUNT):
        slots = np.flatnonzero(target['node_id'][env, 0] >= 0)
        if not slots.size:
            continue
        if target['reverse'][env, 0]:
            slots = slots[::-1]
        envs.append(env)
        tips.append(slots[[0, -1]])
    envs, tips = np.array(envs), np.array(tips)
    env = envs[:, None]
    weights = np.where(target['fixed'][env, 0, tips], 0, bound[env, 0, tips, 0])
    offset = np.asarray(PULLEY['guide_offset'], np.float32)
    result = ops.reference('cable_dynamic_pulley')(
        target['position'][env, 0, tips], target['velocity'][env, 0, tips], weights, PULLEY['center'],
        PULLEY['center_velocity'], state['cable_pulley_length'][envs], PULLEY['radius'], PULLEY['inertia'],
        state['cable_pulley_angle'][envs], state['cable_pulley_speed'][envs], PULLEY['drive_torque'], cases.DT,
        0 if lower is None else lower, PULLEY['max_length'], bound[env, 0, tips, 1:4], offset)
    span = result.center[:, None] + offset - result.position
    distance = np.linalg.norm(span, axis=-1, keepdims=True)
    force = np.zeros_like(target['position'])
    np.add.at(force, (np.broadcast_to(env, tips.shape), 0, tips),
              result.tension[..., None] * np.divide(span, distance, out=np.zeros_like(span), where=distance > 0))
    want = {name: np.array(value, copy=True) for name, value in state.items()}
    want['cable_pulley_angle'][envs] = result.angle
    want['cable_pulley_speed'][envs] = result.angular_velocity
    want['cable_pulley_length'][envs] = result.length
    assert np.any(force != 0)
    loaded(sim, bound, force)
    got = added(sim, *want)
    for name, value in want.items():
        close(got[name], value)
