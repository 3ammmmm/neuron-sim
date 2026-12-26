"""pbd_restart as a tool: a checkpoint taken after one frame-mode step continues in another simulation.

The checkpoint carries positions, velocities and the warm-start distance history; the simulation it
is restored into steps exactly as the one it was taken from.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import pbd
from neuron_sim.sim import Sim
from tests.pbd.core.test_pbd_step_state import FRAME, edges
from tests.runtime.test_step_extension_behaviour import XML

STATE = ('position', 'velocity', 'history_multiplier', 'history_compliance', 'history_valid', 'history_slot',
         'history_timestep')


def frame_sim(terms=(), enabled=None, offset=0.0):
    """Two float64 environments with the frame-mode distance scene attached, both advanced by default.

    ``offset`` moves every node, so the pinned node 0 sits away from the origin.
    """
    inputs = {key: value for key, value in edges(2).items() if key != 'timestep'}
    inputs['position'] = inputs['position'] + offset
    sim = Sim(XML, nenv=2, dtype=np.float64)
    sim.attach(pbd.Options(FRAME, **inputs, enabled=enabled, terms=terms))
    return sim


def test_pbd_restart_tool():
    sim = frame_sim()
    sim.step()
    snapshot = sim.tool('pbd_restart')
    assert isinstance(snapshot, bytes)
    saved = sim.solver('pbd').read(*STATE)
    assert saved['history_valid'].any()
    sim.step()
    expected = sim.solver('pbd').read(*STATE)

    other = frame_sim()
    fresh = other.solver('pbd').read('position')['position']
    assert other.tool('pbd_restart', snapshot=snapshot) is None
    restored = other.solver('pbd').read(*STATE)
    assert not np.array_equal(restored['position'], fresh)
    for name in STATE:
        assert_array_equal(restored[name], saved[name], err_msg=name)
    other.step()
    actual = other.solver('pbd').read(*STATE)
    for name in STATE:
        assert_array_equal(actual[name], expected[name], err_msg=name)


def test_pbd_restart_reset_keeps_current_nodes():
    sim = frame_sim()
    sim.step()
    snapshot = sim.tool('pbd_restart')
    other = frame_sim()
    fresh = other.solver('pbd').read('position', 'velocity')
    other.tool('pbd_restart', snapshot=snapshot, reset=np.array([False, True]))
    restored = other.solver('pbd').read('position', 'velocity', 'history_valid')
    saved = sim.solver('pbd').read('position', 'velocity')
    for name in ('position', 'velocity'):
        assert_array_equal(restored[name][0], saved[name][0])
        assert_array_equal(restored[name][1], fresh[name][1])
    assert not restored['history_valid'][1].any()


def test_pbd_restart_is_not_a_term():
    with pytest.raises(ValueError, match='sim.tool'):
        frame_sim(('pbd_restart',))


def test_pbd_restart_saves_an_environment_never_advanced():
    enabled = np.array([True, False])
    sim = frame_sim(enabled=enabled, offset=1.0)
    start = sim.solver('pbd').read('position', 'velocity')
    sim.step()
    snapshot = sim.tool('pbd_restart')
    saved = sim.solver('pbd').read(*STATE)
    assert saved['history_valid'][0].any() and not saved['history_valid'][1].any()
    for name in ('position', 'velocity'):
        assert_array_equal(saved[name][1], start[name][1], err_msg=name)
    sim.step()
    expected = sim.solver('pbd').read(*STATE)

    other = frame_sim(enabled=enabled, offset=1.0)
    other.tool('pbd_restart', snapshot=snapshot)
    other.step()
    actual = other.solver('pbd').read(*STATE)
    for name in STATE:
        assert_array_equal(actual[name][0], expected[name][0], err_msg=name)
        if name != 'history_timestep':
            assert_array_equal(actual[name][1], expected[name][1], err_msg=name)
    assert isinstance(other.tool('pbd_restart'), bytes)


def test_pbd_restart_saves_before_any_step():
    sim = frame_sim(offset=1.0)
    snapshot = sim.tool('pbd_restart')
    start = sim.solver('pbd').read('position', 'velocity')
    other = frame_sim(offset=1.0)
    other.tool('pbd_restart', snapshot=snapshot)
    restored = other.solver('pbd').read('position', 'velocity', 'history_valid')
    for name in ('position', 'velocity'):
        assert_array_equal(restored[name], start[name], err_msg=name)
    assert not restored['history_valid'].any()


def test_pbd_restart_reset_and_the_masks_take_lists():
    sim = frame_sim()
    sim.step()
    snapshot = sim.tool('pbd_restart')
    listed, arrayed = frame_sim(), frame_sim()
    listed.tool('pbd_restart', snapshot=snapshot, reset=[False, True])
    arrayed.tool('pbd_restart', snapshot=snapshot, reset=np.array([False, True]))
    expected = arrayed.solver('pbd').read(*STATE)
    for name, value in listed.solver('pbd').read(*STATE).items():
        assert_array_equal(value, expected[name], err_msg=name)
    with pytest.raises(ValueError, match='boolean reset'):
        listed.tool('pbd_restart', snapshot=snapshot, reset=[True])

    solver = listed.solver('pbd')
    solver.write(enabled=[True, False], distance_valid=[[True, True], [True, False]])
    assert_array_equal(solver.read('enabled')['enabled'], [True, False])
    assert_array_equal(solver.read('distance_valid')['distance_valid'], [[True, True], [True, False]])
    with pytest.raises(ValueError, match='invalid mask: pbd_enabled; expected a bool array'):
        solver.write(enabled=[1, 0])
    with pytest.raises(ValueError, match='invalid mask: pbd_enabled'):
        solver.write(enabled=[True])
