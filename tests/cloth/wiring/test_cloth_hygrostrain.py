"""cloth_hygrostrain as the membrane of the cloth step: Options(membrane='hygrostrain')."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

PARAMETERS = dict(dry_mass=.1, alpha_warp=.1, alpha_weft=.05, warp=4., weft=3., shear=1.)
WATER = np.array([.02, .05], np.float32)


def stepped(water):
    model, snapshot = case.panel()
    return model, *case.stepped(model, snapshot, uv=case.PANEL_UV, membrane='hygrostrain',
                                parameters={'cloth_hygrostrain': PARAMETERS}, fields={'cloth_face_water': water})[1:]


def test_cloth_hygrostrain_membrane():
    model, before, after = stepped(WATER)
    values = {key: value for key, value in PARAMETERS.items() if key != 'dry_mass'}
    for row, count in enumerate(before['count']):
        live = (slice(row, row + 1), slice(None, count))
        expected = ops.reference('cloth_hygrostrain')(
            case.face_uv(case.PANEL_UV, model, before['face_id'][row]), before['position'][live],
            before['faces'][row], before['cloth_face_water'][row:row + 1] / np.float32(PARAMETERS['dry_mass']),
            **values)
        assert_array_equal(after['triangle_force'][row], expected.face_force[0])
    case.check_motion(before, after)
    assert_array_equal(after['cloth_face_water'], before['cloth_face_water'])
    _, _, dry = stepped(0.)
    assert not np.array_equal(after['triangle_force'], dry['triangle_force'])
