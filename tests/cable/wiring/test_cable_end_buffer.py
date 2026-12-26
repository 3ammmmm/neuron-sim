"""End buffers switched on as a cable term: before the step every buffered end advances its carriage, the end
node takes the carriage mass and the support reaction reaches the external force of the bound frame."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_heat import heated
from tests.cable.wiring.test_cable_sliding_mass import rows
from tests.cable.wiring.test_cable_twist import added

BUFFER = dict(ends=(False, True), origin=cases.POSE[-1], axis=(1, 0, 0), mass=2.0, stiffness=0.5, damping=0.25,
              lower=-0.5, upper=0.5)


def loaded(sim, bound, force, mass=None):
    """Step once; the controls of the bound frame are ``bound`` with the nodal ``force`` added and, where
    ``mass`` is positive, its inverse as the ``inv_mass`` control."""
    sim.step()
    controls = sim._data.controls
    close(controls[..., 1:4], bound[..., 1:4] + force)
    if mass is None:
        equal(controls[..., 0], bound[..., 0])
    else:
        close(controls[..., 0], np.where(mass > 0, 1 / np.where(mass > 0, mass, 1), bound[..., 0]))
    equal(controls[..., 4:], bound[..., 4:])


@pytest.mark.simulator
def test_end_buffer_term():
    sim, target, _ = heated(ops.Use('cable_end_buffer', **BUFFER), state={})
    bound = sim._data.controls.copy()
    state = added(sim, 'cable_buffer_displacement', 'cable_buffer_speed')
    reference = ops.reference('cable_end_buffer')
    want = {name: np.array(value, copy=True) for name, value in state.items()}
    force = np.zeros_like(target['position'])
    mass = np.zeros(target['position'].shape[:-1], np.float32)
    axis = np.asarray(BUFFER['axis'], np.float32)
    for env, slots in rows(target, material=True):
        tip, other = slots[-1], slots[-2]
        segment = min(tip, other)
        displacement = state['cable_buffer_displacement'][env, 0, 1]
        delta = target['position'][env, 0, other] - (BUFFER['origin'] + displacement * axis)
        length = np.linalg.norm(delta)
        pull = bound[env, 0, segment, 8] * max(length - target['reference_length'][env, 0, segment], 0)
        result = reference(BUFFER['origin'], axis, displacement, state['cable_buffer_speed'][env, 0, 1],
                           (pull * delta / length).astype(np.float32)[None], BUFFER['mass'], BUFFER['stiffness'],
                           BUFFER['damping'], BUFFER['lower'], BUFFER['upper'], cases.DT)
        want['cable_buffer_displacement'][env, 0, 1] = result.displacement[0]
        want['cable_buffer_speed'][env, 0, 1] = result.speed[0]
        force[env, 0, tip] = result.support_reaction[0]
        mass[env, 0, tip] = BUFFER['mass']
    assert np.any(force != 0)
    loaded(sim, bound, force, mass)
    got = added(sim, *want)
    for name, value in want.items():
        close(got[name], value)
