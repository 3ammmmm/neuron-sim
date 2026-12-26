"""cloth_thermal_relaxation as the membrane of the cloth step: Options(membrane='thermal_relaxation')."""

from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

PARAMETERS = dict(reference_temperature=300., stiffness=(4., 3., 1.),
                  branch_stiffness=((2., 1., .5), (1., .5, .25)), reference_time=((.1,), (1.,)), shift_rate=.05)


def test_cloth_thermal_relaxation_membrane():
    model, snapshot = case.panel()
    sim, before, after = case.stepped(model, snapshot, uv=case.PANEL_UV, membrane='thermal_relaxation',
                                      parameters={'cloth_thermal_relaxation': PARAMETERS},
                                      fields={'cloth_temperature': 320.})
    assert before['cloth_relaxation_history'].shape[1:] == (model.nface, 2, 3)
    assert not before['cloth_relaxation_history'].any()
    for state, result in ((before, after), (after, None)):
        if result is None:
            sim.step(1)
            result = sim.solver('cloth').read()
        for row, count in enumerate(state['count']):
            live = (slice(row, row + 1), slice(None, count))
            expected = ops.reference('cloth_thermal_relaxation')(
                case.face_uv(case.PANEL_UV, model, state['face_id'][row]), state['position'][live],
                state['faces'][row], state['cloth_temperature'][live], **PARAMETERS, dt=case.DT,
                history=state['cloth_relaxation_history'][row:row + 1])
            assert_array_equal(result['triangle_force'][row], expected.face_force[0])
            assert_array_equal(result['cloth_relaxation_history'][row], expected.history[0])
        case.check_motion(state, result)
    assert after['cloth_relaxation_history'].any()
