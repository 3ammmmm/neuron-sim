"""cloth_cyclic_damage as the membrane of the cloth step: Options(membrane='cyclic_damage')."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

PARAMETERS = dict(warp=4., weft=3., shear=1., rate=.5, residual=.25)
HISTORY = ('previous', 'direction', 'reversal', 'damage')


def test_cloth_cyclic_damage_membrane():
    model, snapshot = case.panel()
    sim, before, after = case.stepped(model, snapshot, uv=case.PANEL_UV, membrane='cyclic_damage',
                                      parameters={'cloth_cyclic_damage': PARAMETERS})
    sim.step(1)
    later = sim.solver('cloth').read()
    history = ops.reference('cloth_cyclic_damage', 'CyclicHistory')
    fatigue = ops.reference('cloth_cyclic_damage')
    for state, result in ((before, after), (after, later)):
        for row, count in enumerate(state['count']):
            order = state['face_id'][row]
            expected = fatigue(case.face_uv(case.PANEL_UV, model, order), state['position'][row:row + 1, :count],
                               state['faces'][row], 4., 3., 1., .5,
                               history(*(state[name][row:row + 1] for name in HISTORY)), residual=.25)
            assert_array_equal(result['triangle_force'][row], expected.face_force[0])
            for name, value in zip(HISTORY, expected.history, strict=True):
                assert_array_equal(result[name][row], value[0], err_msg=name)
        case.check_motion(state, result)
    assert after['previous'].any()


def test_cloth_cyclic_damage_per_face_rate():
    """A (F,) rate is per face and a (3,) residual per mode; both reach the operator in face slot order."""
    model, snapshot = case.panel()
    rate, residual = np.array([.5, 2.], np.float32), np.array([.25, .5, 1.], np.float32)
    parameters = dict(PARAMETERS, rate=rate, residual=residual)
    sim, before, after = case.stepped(model, snapshot, uv=case.PANEL_UV, membrane='cyclic_damage',
                                      parameters={'cloth_cyclic_damage': parameters})
    history = ops.reference('cloth_cyclic_damage', 'CyclicHistory')
    fatigue = ops.reference('cloth_cyclic_damage')
    for row, count in enumerate(before['count']):
        order = before['face_id'][row]
        expected = fatigue(case.face_uv(case.PANEL_UV, model, order), before['position'][row:row + 1, :count],
                           before['faces'][row], 4., 3., 1., rate[order][:, None],
                           history(*(before[name][row:row + 1] for name in HISTORY)), residual=residual)
        assert_array_equal(after['triangle_force'][row], expected.face_force[0])
        for name, value in zip(HISTORY, expected.history, strict=True):
            assert_array_equal(after[name][row], value[0], err_msg=name)
    case.check_motion(before, after)
