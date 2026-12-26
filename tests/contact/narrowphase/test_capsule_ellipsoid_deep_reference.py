"""Deep witnesses from the first delivery, in capsule–ellipsoid order."""

from itertools import product

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.capsule_ellipsoid_contacts import contacts
from tests.contact.narrowphase.test_capsule_ellipsoid_contacts import MODEL


def _symmetric_record(contact, center, signs):
    """Reflect both witnesses and preserve C's tangent seed and right-handed frame."""
    frame = contact.frame.reshape(3, 3) * signs
    tangent_axis = 1 if abs(frame[0, 1]) < .5 else 2
    frame[1] *= signs[tangent_axis]
    frame[2] *= np.prod(signs) * signs[tangent_axis]
    return dict(contact_dist=contact.dist, contact_pos=center + signs * (contact.pos - center),
                contact_frame=frame)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('offset', 'quat'), [
    ((.05, 0, 0), (1, 0, 0, 0)),
    ((0, 0, 0), (.96, .21, .15, -.09)),
], ids=['eccentric-symmetric', 'concentric-rotated'])
def test_deep_reference(offset, quat, dtype):
    model = mujoco.MjModel.from_xml_string(MODEL)
    data = mujoco.MjData(model)
    data.qpos[:3] = (.02, -.014, .031)
    data.qpos[7:10] = data.qpos[:3] + offset
    data.qpos[10:14] = quat / np.linalg.norm(quat)
    mujoco.mj_kinematics(model, data)
    centers, matrices, sizes = (value.astype(dtype) for value in
                                (data.geom_xpos, data.geom_xmat.reshape(2, 3, 3), model.geom_size))
    data.geom_xpos[:], data.geom_xmat[:], model.geom_size[:] = centers, matrices.reshape(2, 9), sizes
    mujoco.mj_collision(model, data)
    assert data.ncon == 1
    contact = data.contact[0]
    assert tuple(contact.geom) == (0, 1)

    valid, dist, pos, frame = contacts(centers[0], matrices[0], sizes[0], centers[1], matrices[1], sizes[1])
    assert valid.dtype == np.bool_ and valid.shape == () and valid == data.ncon
    want = dict(contact_dist=contact.dist, contact_pos=contact.pos, contact_frame=contact.frame.reshape(3, 3))
    if dtype == np.float32:
        reflections = product([1], [1, -1], [1, -1]) if any(offset) else [(1, 1, 1), (-1, -1, -1)]
        candidates = [_symmetric_record(contact, data.geom_xpos[0], np.array(signs)) for signs in reflections]
        want = min(candidates, key=lambda record: np.linalg.norm(record['contact_pos'] - pos))
    assert_fields(dict(contact_dist=dist, contact_pos=pos, contact_frame=frame), want,
                  'narrowphase_capsule_ellipsoid', dtype=dtype)
