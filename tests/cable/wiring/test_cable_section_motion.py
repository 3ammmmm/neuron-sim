"""Section rotation switched on as a cable term: the section orientations and angular velocities after a step
match the operator."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_heat import heated
from tests.cable.wiring.test_cable_shear import section_spins
from tests.cable.wiring.test_cable_twist import added, stepped

MOTION = dict(inertia=(0.5, 0.75, 0.25), endpoint_torque=((0, 0, 0.125), (0, -0.0625, 0)), offset=0, force=0)


@pytest.mark.simulator
def test_section_motion_term():
    sim, _, _ = heated(ops.Use('cable_section_motion', **MOTION), state={'cable_section_omega': section_spins()})
    state = added(sim, 'cable_section_quat', 'cable_section_omega')
    sim.step()
    snapshot = sim.solver('cable').read()
    reference = ops.reference('cable_section_motion')
    want = stepped(snapshot, state, lambda group, rows: reference(
        rows['cable_section_quat'], rows['cable_section_omega'], MOTION['inertia'], cases.DT,
        MOTION['endpoint_torque'], MOTION['offset'], MOTION['force']),
        {'next_quat': 'cable_section_quat', 'next_omega': 'cable_section_omega'},
        segment=('cable_section_quat', 'cable_section_omega'))
    assert np.any(want['cable_section_quat'] != state['cable_section_quat'])
    got = added(sim, 'cable_section_quat', 'cable_section_omega')
    close(got['cable_section_quat'], want['cable_section_quat'])
    close(got['cable_section_omega'], want['cable_section_omega'])
