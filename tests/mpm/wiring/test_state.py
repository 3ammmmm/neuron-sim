"""The constant axes of the MPM added state: sizes read from operator constants, bad constants refused by name."""

import numpy as np
import pytest

from neuron_sim.errors import OptionsError
from neuron_sim.mpm.wiring import state


PER_SLOT = 'must be an array with one entry per slot on its last axis, not a scalar'


@pytest.mark.parametrize('operator, key, value, message', [
    ('mpm_inlet_spawn', 'mass_rate', 2., PER_SLOT),
    ('mpm_thermal_inlet', 'mass_rate', 2., PER_SLOT),
    ('mpm_open_port', 'count', 3, PER_SLOT),
    ('mpm_contact_heat_network', 'resistance', 1., PER_SLOT),
    ('mpm_active_grid', 'capacity', 2.5, 'must be an int table capacity'),
    ('mpm_active_grid', 'capacity', True, 'must be an int table capacity'),
    ('mpm_recirculation', 'capacity', -1, 'must be at least zero'),
])
def test_constant_axes_refuse_constants_they_cannot_measure(operator, key, value, message):
    with pytest.raises(OptionsError, match=f"mpm Options.terms: '{operator}' constant {key} {message}"):
        state._constant_axes((operator,), {operator: {key: value}})


def test_constant_axes_read_their_lengths():
    assert state._constant_axes(('mpm_inlet_spawn',), {'mpm_inlet_spawn': {'mass_rate': np.ones(4)}})['inlet'] == 4
    assert state._constant_axes(('mpm_active_grid',), {'mpm_active_grid': {'capacity': np.int64(6)}})['active'] == 6
