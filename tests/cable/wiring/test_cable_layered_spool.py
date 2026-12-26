"""A layered drum switched on as a cable term: before the step the drum at the last end of the cable advances
under the committed tension of its end segment, and the cable it pays out sets the speed control of that segment."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import COUNT, close
from tests.cable.wiring.test_cable_heat import heated
from tests.cable.wiring.test_cable_sliding_mass import rows
from tests.cable.wiring.test_cable_twist import added

SPOOL = dict(ends=(False, True), drive_torque=0.0625, core_radius=0.125, width=0.0625, diameter=0.0125, layers=3,
             inertia=0.25)


@pytest.mark.simulator
def test_layered_spool_term():
    angle = np.full((COUNT, 1, 2), 10, np.float32)
    # The case grid is slack (lengths 1.25 over node spacings near 0.9): the last segment gets a length below its
    # spacing (0.875 in the pose), so the drum's end segment is taut after the first step and the second step's
    # drum feels a tension.
    sim, _, _ = heated(ops.Use('cable_layered_spool', **SPOOL), state={'cable_drum_angle': angle},
                       length={-1: 0.8125})
    sim.step()
    snapshot = sim.solver('cable').read()
    state = added(sim, 'cable_drum_angle', 'cable_drum_speed')
    pull = np.zeros(COUNT, np.float32)
    segment = np.zeros(COUNT, np.intp)
    for env, slots in rows(snapshot, material=True):
        segment[env] = min(slots[-1], slots[-2])
        pull[env] = max(snapshot['tension'][env, 0, segment[env]], 0)
    assert np.any(pull > 0)
    sim.step()
    result = ops.reference('cable_layered_spool')(
        state['cable_drum_angle'][:, 0, 1], state['cable_drum_speed'][:, 0, 1], SPOOL['drive_torque'], pull,
        SPOOL['core_radius'], SPOOL['width'], SPOOL['diameter'], SPOOL['layers'], SPOOL['inertia'], cases.DT)
    want = {name: np.array(value, copy=True) for name, value in state.items()}
    want['cable_drum_angle'][:, 0, 1] = result.angle
    want['cable_drum_speed'][:, 0, 1] = result.angular_velocity
    got = added(sim, *want)
    for name, value in want.items():
        close(got[name], value)
    assert np.any(result.actual_change != 0)
    driven = np.array([env for env, _ in rows(snapshot)])
    close(sim._data.controls[driven, 0, segment[driven], 11], result.actual_change[driven] / cases.DT)
