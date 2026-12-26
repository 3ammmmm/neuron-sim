"""cloth_hygro_seam as the membrane of the cloth step: Options(membrane='hygro_seam')."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.cloth.seams.cloth_hygro_seam.static import edge_frames
from tests.cloth.wiring import case

SEAMS = np.array([[0, 1, 0, 1]])
PARAMETERS = dict(dry_mass=.1, alpha_warp=.1, alpha_weft=.05, warp=4., weft=3., shear=1., seams=SEAMS,
                  coupling=2., stiffness=3.)
WATER = np.array([.02, .05], np.float32)


def test_cloth_hygro_seam_membrane():
    model, snapshot = case.panel()
    _, before, after = case.stepped(model, snapshot, uv=case.PANEL_UV, membrane='hygro_seam',
                                    parameters={'cloth_hygro_seam': PARAMETERS}, fields={'cloth_face_water': WATER})
    _, _, plain = case.stepped(model, snapshot)
    values = {key: value for key, value in PARAMETERS.items() if key not in ('dry_mass', 'seams')}
    seam_force = np.zeros_like(before['position'])
    for row, count in enumerate(before['count']):
        live = (slice(row, row + 1), slice(None, count))
        order = before['face_id'][row]
        seams = np.concatenate((case.slot_of(before, row, SEAMS[:, :2]), np.argsort(order)[SEAMS[:, 2:]]), axis=1)
        expected = ops.reference('cloth_hygro_seam')(
            case.face_uv(case.PANEL_UV, model, order), before['position'][live], before['faces'][row], seams,
            before['cloth_face_water'][row:row + 1] / np.float32(PARAMETERS['dry_mass']), **values,
            fixed=before['fixed'][live])
        assert_array_equal(after['triangle_force'][row], expected.face_force[0])
        nodes, _ = edge_frames(before['faces'][row], seams)
        np.add.at(seam_force[row, :count], nodes, expected.seam_force[0])
    assert seam_force.any()
    assert_allclose(after['external_force'], plain['external_force'] + seam_force, rtol=1e-6, atol=1e-7)
    case.check_motion(before, after)
