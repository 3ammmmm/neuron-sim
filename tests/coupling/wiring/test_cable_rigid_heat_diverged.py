"""cable_rigid_heat holds an environment whose cable or body temperatures are not finite.

The term runs on the link state directly (no Sim): one cable of five live nodes per environment, joined at both
ends to bodies 1 and 2. A NaN in one environment's ``temperature_body`` (or in a live cable segment) neither stops
the batch nor exchanges: that row keeps its cable and body temperatures, its previous grid keeps ``old``, and the
other rows exchange as the reference gives on the clean state.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.coupling.wiring import cable_rigid_heat as wiring

DT = .5
JOINTS = np.array([[0, 1], [4, 2]], np.int32)
CONSTANTS = dict(node_capacity=2., body_capacity=4., joints=JOINTS, contact_length=.5, resistance=.25)
NENV = 3


def _state():
    temperature = (300 + np.arange(NENV * 4, dtype=np.float32).reshape(NENV, 1, 4) / 8).astype(np.float32)
    node_id = np.broadcast_to(np.arange(5, dtype=np.int64), (NENV, 1, 5)).copy()
    body = (330 + np.arange(NENV * 3, dtype=np.float32).reshape(NENV, 3) / 4).astype(np.float32)
    old = (temperature - np.float32(1)).astype(np.float32)
    return dict(temperature=temperature, node_id=node_id, body_temperature=body, old=old)


def _expected(state):
    # joint nodes 0 and 4 are the two ends of the cable; they bound segments 0 and 3
    node_temperature = np.zeros((NENV, 5), np.float32)
    node_temperature[:, [0, 4]] = state['temperature'][:, 0, [0, 3]]
    return ops.reference('cable_rigid_heat')(node_temperature, state['body_temperature'], dt=np.float32(DT),
                                             **CONSTANTS)


def test_diverged_counts_a_non_finite_body_temperature():
    state = _state()
    assert not wiring.diverged(state['temperature'], state['node_id'], state['body_temperature']).any()
    state['body_temperature'][1, 0] = np.nan   # a body no joint names counts too: the operator refuses it
    state['body_temperature'][2, 2] = np.inf
    assert_array_equal(wiring.diverged(state['temperature'], state['node_id'], state['body_temperature']),
                       [False, True, True])
    # without body temperatures only the cable counts
    assert not wiring.diverged(state['temperature'], state['node_id']).any()


@pytest.mark.parametrize('field', ['body_temperature', 'temperature'])
def test_diverged_row_keeps_its_temperatures(field):
    state = _state()
    expected = _expected(state)
    poisoned = {name: value.copy() for name, value in state.items()}
    if field == 'body_temperature':
        poisoned[field][1, 1] = np.nan
    else:
        poisoned[field][1, 0, 2] = np.nan
    result = wiring.entry(**poisoned, opt=SimpleNamespace(timestep=DT), device='reference', **CONSTANTS)
    rows = [0, 2]
    grid = result['grid_temperature']
    assert_array_equal(grid[rows][:, 0, [0, 3]], expected.node_temperature[rows][:, [0, 4]])
    assert_array_equal(grid[rows][:, 0, 1:3], state['temperature'][rows][:, 0, 1:3])
    assert_array_equal(result['old_temperature'][rows], grid[rows])
    assert_array_equal(result['temperature_body'][rows], expected.body_temperature[rows])
    # the diverged row exchanges nothing: its cable, previous grid and body temperatures stay (NaN included)
    assert_array_equal(grid[1], poisoned['temperature'][1])
    assert_array_equal(result['old_temperature'][1], poisoned['old'][1])
    assert_array_equal(result['temperature_body'][1], poisoned['body_temperature'][1])
    assert not np.array_equal(expected.body_temperature[1], state['body_temperature'][1])


def test_every_row_diverged_skips_the_operator():
    state = _state()
    state['body_temperature'][:, 0] = np.nan
    result = wiring.entry(**state, opt=SimpleNamespace(timestep=DT), device='reference', **CONSTANTS)
    assert_array_equal(result['grid_temperature'], state['temperature'])
    assert_array_equal(result['old_temperature'], state['old'])
    assert_array_equal(result['temperature_body'], state['body_temperature'])
