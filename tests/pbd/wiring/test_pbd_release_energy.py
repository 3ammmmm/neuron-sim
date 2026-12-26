"""pbd_release_energy as a before term of the frame step: the stretched compliant link 0-1 is released.

Expected: the operator on the start state, then a frame scene without the term that starts from the
velocities and distance mask the operator returns.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.pbd.core.test_pbd_step_state import FRAME, edges
from tests.pbd.wiring.test_pbd_axial_creep import ENABLED, NENV, attached, rows
from tests.runtime.test_step_extension_behaviour import XML

CONSTANTS = dict(return_fraction=rows([.5, .5]))
CARRIED = dict(release_released=rows([False, False], bool), release_request=rows([True, False], bool))


def framed(*terms, carried=None, velocity=None, distance_valid=None):
    """A Sim with the frame-mode edge scene; the second environment is disabled."""
    inputs = edges(NENV)
    del inputs['timestep']
    if velocity is not None:
        inputs['velocity'] = velocity
    if distance_valid is not None:
        ids, rest, soft, _ = inputs['families']['distance']
        inputs['families'] = {'distance': (ids, rest, soft, distance_valid)}
    sim = Sim(XML, nenv=NENV, dtype=np.float64)
    sim.attach(ns.pbd.Options(FRAME, **inputs, terms=terms, carried=carried))
    sim.solver('pbd').write(enabled=ENABLED)
    return sim


def test_release_energy_settles_before_the_frame_step():
    inputs = edges(NENV)
    ids, rest, soft, enabled = inputs['families']['distance']
    history = ops.reference('pbd_frame_history', 'FrameHistory')(
        inputs['timestep'], np.broadcast_to(ids, enabled.shape).copy(), FRAME.endpoints('distance'), rest, soft,
        np.zeros(enabled.shape, bool), np.zeros(enabled.shape))
    result = ops.reference('pbd_release_energy')(
        inputs['position'], inputs['velocity'], inputs['inv_mass'], inputs['valid'], enabled, history,
        CARRIED['release_request'], CONSTANTS['return_fraction'], released=CARRIED['release_released'])
    assert result.returned[0, 0] > 0
    sim = framed(ops.Use('pbd_release_energy', **CONSTANTS), carried=CARRIED)
    plain = framed(velocity=result.velocity, distance_valid=result.constraint_valid)
    sim.step()
    plain.step()
    actual = sim.solver('pbd').read()
    expected = plain.solver('pbd').read('position', 'velocity')
    for name in ('position', 'velocity'):
        assert_allclose(actual[name][ENABLED], expected[name][ENABLED], rtol=1e-12, atol=1e-14)
        assert_array_equal(actual[name][~ENABLED], inputs[name][~ENABLED])
    assert_array_equal(actual['distance_valid'][ENABLED], result.constraint_valid[ENABLED])
    assert_array_equal(actual['distance_valid'][~ENABLED], enabled[~ENABLED])
    assert_array_equal(actual['release_released'][ENABLED], result.released[ENABLED])
    assert_array_equal(actual['release_released'][~ENABLED], False)


def test_release_energy_needs_frame_mode_constants_and_carried_fields():
    with pytest.raises(ValueError, match='frame'):
        attached(ops.Use('pbd_release_energy', **CONSTANTS), carried=CARRIED)
    with pytest.raises(ValueError, match='carried fields missing'):
        framed(ops.Use('pbd_release_energy', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        framed(ops.Use('pbd_release_energy'), carried=CARRIED)
