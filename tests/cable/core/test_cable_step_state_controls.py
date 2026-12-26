"""cable_step_state.check_controls: the control check without the device toolchain (cpu host paths use it)."""

import numpy as np
import pytest

from neuron_sim.cable.core import cable_step_state
from neuron_sim.errors import OptionsError

TARGET = {'arc': np.zeros((2, 1, 5), np.float32)}


def test_checked_values_come_back_in_their_grid_shapes():
    values = cable_step_state.check_controls(TARGET, dict(inv_mass=1., external_force=(0, 0, -9.8), speed=-1.,
                                                          max_length=np.inf))
    assert values['inv_mass'].shape == (2, 1, 5)
    assert values['external_force'].shape == (2, 1, 5, 3)
    assert values['speed'].shape == (2, 1, 4)
    assert values['max_length'].dtype == np.float32


@pytest.mark.parametrize('controls, kept', [
    (dict(min_length=2.), dict(max_length=1.)),
    (dict(max_length=1.), dict(min_length=np.full((2, 1, 4), 2.))),
])
def test_a_bound_given_alone_is_compared_with_the_kept_one(controls, kept):
    with pytest.raises(OptionsError, match='min_length must not exceed max_length'):
        cable_step_state.check_controls(TARGET, controls, kept=kept)
    cable_step_state.check_controls(TARGET, controls)


@pytest.mark.parametrize('controls, message', [
    (dict(previous={}), r"controls\['previous'\] is resident history"),
    (dict(gravity=1.), r"unknown controls \['gravity'\]"),
    (dict(speed=np.nan), r"controls\['speed'\] must be finite"),
    (dict(min_length=-1.), r"controls\['min_length'\] must be finite and nonnegative"),
])
def test_the_label_starts_every_message(controls, message):
    with pytest.raises(OptionsError, match=f'^my link: {message}'):
        cable_step_state.check_controls(TARGET, controls, label='my link')


def test_the_default_label_names_the_controls_field():
    with pytest.raises(OptionsError, match=r"^cable Options\.controls: controls\['inv_mass'\]"):
        cable_step_state.check_controls(TARGET, dict(inv_mass=-1.))
