"""cloth_plastic_metric as the membrane of the cloth step: Options(membrane='plastic_metric')."""

from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

PARAMETERS = dict(warp=4., weft=3., shear=1., warp_yield=.01, weft_yield=.02)


def test_cloth_plastic_metric_membrane():
    model, snapshot = case.panel()
    sim, before, after = case.stepped(model, snapshot, uv=case.PANEL_UV, membrane='plastic_metric',
                                      parameters={'cloth_plastic_metric': PARAMETERS})
    for state, result in ((before, after), (after, None)):
        if result is None:
            sim.step(1)
            result = sim.solver('cloth').read()
        for row, count in enumerate(state['count']):
            order = state['face_id'][row]
            expected = ops.reference('cloth_plastic_metric')(
                case.face_uv(case.PANEL_UV, model, order), state['position'][row:row + 1, :count],
                state['faces'][row], **PARAMETERS, plastic_stretch=state['plastic_stretch'][row:row + 1])
            assert_array_equal(result['triangle_force'][row], expected.face_force[0])
            assert_array_equal(result['plastic_stretch'][row], expected.plastic_stretch[0])
        case.check_motion(state, result)
    assert (after['plastic_stretch'] > 1).any()
