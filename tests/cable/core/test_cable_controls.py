"""Cable controls are checked by name, shape and value before any frame is bound, the same on every device."""

import numpy as np
import pytest

from neuron_sim.errors import OptionsError

pytestmark = pytest.mark.simulator

TARGET = {'arc': np.zeros((2, 1, 5), np.float32)}


def check(**controls):
    from neuron_sim.cable.core import cable_step_entry

    cable_step_entry.check_controls(TARGET, controls)


def test_good_controls_pass():
    check(inv_mass=np.ones((2, 1, 5)), external_force=[0, 0, -9.8], stiffness=np.full((2, 1, 4), 100.),
          min_length=.5, max_length=np.inf, speed=-1.)


@pytest.mark.parametrize('controls, message', [
    (dict(previous={}), r"controls\['previous'\] is resident history, not a control"),
    (dict(gravity=1.), r"unknown controls \['gravity'\]"),
    (dict(inv_mass=-1.), r"controls\['inv_mass'\] must be finite and nonnegative"),
    (dict(stiffness=np.nan), r"controls\['stiffness'\] must be finite and nonnegative"),
    (dict(damping=1e39), r"controls\['damping'\] must be finite and nonnegative"),
    (dict(speed=np.inf), r"controls\['speed'\] must be finite"),
    (dict(max_length=-np.inf), r"controls\['max_length'\] must be finite or \+inf"),
    (dict(external_force=np.zeros((2, 1, 5, 2))), r"controls\['external_force'\] must be float values that broadcast"),
    (dict(stiffness=np.ones(5)), r"controls\['stiffness'\] must be float values that broadcast to \(2, 1, 4\)"),
    (dict(bending_stiffness='stiff'), r"controls\['bending_stiffness'\] must be float values"),
    (dict(min_length=2., max_length=1.), 'controls min_length must not exceed max_length'),
])
def test_bad_controls_are_refused(controls, message):
    with pytest.raises(OptionsError, match=f'cable Options.controls: {message}'):
        check(**controls)


def test_the_checked_names_are_the_controls_bind_takes():
    import inspect

    from neuron_sim.cable.core import cable_step_entry, cable_step_state

    names = tuple(name for name, item in inspect.signature(cable_step_entry.bind).parameters.items()
                  if item.kind is item.KEYWORD_ONLY and name != 'previous')
    assert names == cable_step_state.CONTROLS


@pytest.mark.parametrize('controls', [None, [1., 2.], 3.])
def test_controls_that_are_not_a_mapping_are_refused(controls):
    """Options.controls that is not a mapping is refused by name before any control is read."""
    from types import SimpleNamespace

    from neuron_sim import cable

    options = cable.Options(target=TARGET, materials={}, controls=controls)
    with pytest.raises(OptionsError, match='cable Options.controls: a mapping of control name to value, got'):
        options.attach(SimpleNamespace(_adapter=None, _device='sim'))
