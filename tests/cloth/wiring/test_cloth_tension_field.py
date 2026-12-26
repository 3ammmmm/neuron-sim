"""cloth_tension_field inside the orthotropic membrane of the cloth step: Options(membrane='tension_field')."""

import numpy as np
from numpy.testing import assert_allclose

from neuron_sim import ops
from tests.cloth.wiring import case

PARAMETERS = dict(warp=2., weft=1.5, shear=.5)


def orthotropic_stress(uv, position, faces):
    """Membrane stress (E, F, 2, 2) without the area factor: the stiffness times the Green strain modes
    (warp, weft, engineering shear) of the deformation gradient over the warp/weft triangles."""
    rest = (uv[:, 1:] - uv[:, :1]).swapaxes(-1, -2)
    points = position[:, faces]
    gradient = (points[:, :, 1:] - points[:, :, :1]).swapaxes(-1, -2) @ np.linalg.inv(rest)
    green = .5 * (gradient.swapaxes(-1, -2) @ gradient - np.eye(2, dtype=position.dtype))
    along, across, shear = PARAMETERS['warp'] * green[..., 0, 0], PARAMETERS['weft'] * green[..., 1, 1], \
        PARAMETERS['shear'] * 2 * green[..., 0, 1]
    return np.stack((along, shear, shear, across), axis=-1).reshape(*green.shape[:-2], 2, 2).astype(position.dtype)


def test_cloth_tension_field_membrane():
    model, snapshot = case.panel()
    snapshot.position[:, 1, 0] = .75
    _, before, after = case.stepped(model, snapshot, uv=case.PANEL_UV, membrane='tension_field',
                                    parameters={'cloth_tension_field': PARAMETERS})
    tension_field = ops.reference('cloth_tension_field')
    for row, count in enumerate(before['count']):
        uv = case.face_uv(case.PANEL_UV, model, before['face_id'][row])
        position, faces = before['position'][row:row + 1, :count], before['faces'][row]
        relaxed = tension_field(uv, position, faces, orthotropic_stress(uv, position, faces))
        assert relaxed.valid.all()
        assert (relaxed.principal_stress[..., 1] < 0).any()
        assert (np.linalg.eigvalsh(relaxed.effective_stress.astype(np.float64)) >= -1e-6).all()
        assert_allclose(after['triangle_force'][row], relaxed.force[0], rtol=1e-5, atol=1e-6)
    case.check_motion(before, after)
