from dataclasses import dataclass

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.sphere_ellipsoid_contacts import contacts
from neuron_sim.types import Option


@dataclass
class MixedBatch:
    ids: tuple
    radius: np.floating
    size: np.ndarray
    sphere_pos: np.ndarray
    ellipsoid_pos: np.ndarray
    ellipsoid_mat: np.ndarray
    opt: Option
    answers: list


def _xml_vector(values):
    return ' '.join(format(value, '.17g') for value in values)


def _c_answer(radius, size, center, origin, rotation, opt):
    model = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option><flag nativeccd="enable"/></option><worldbody>
      <geom name="ellipsoid" type="ellipsoid" size="{_xml_vector(size)}" pos="{_xml_vector(origin)}"/>
      <body><freejoint/><geom name="sphere" type="sphere" size="{radius:.17g}"/></body>
      </worldbody><contact><pair geom1="sphere" geom2="ellipsoid" margin="0"/></contact></mujoco>''')
    model.opt.ccd_iterations = opt.ccd_iterations
    model.opt.ccd_tolerance = opt.ccd_tolerance
    data = mujoco.MjData(model)
    data.qpos[:3] = center
    mujoco.mj_kinematics(model, data)
    sphere = model.geom('sphere').id
    ellipsoid = model.geom('ellipsoid').id
    data.geom_xmat[ellipsoid] = rotation.ravel()
    mujoco.mj_collision(model, data)
    assert data.ncon == 1
    contact = data.contact[0]
    np.testing.assert_array_equal(contact.geom, [sphere, ellipsoid])
    return dict(ncon=data.ncon, contact_geom=contact.geom.copy(), contact_dist=contact.dist,
                contact_pos=contact.pos.copy(), contact_frame=contact.frame.reshape(3, 3).copy())


def mixed_batch(dtype, ids=('shallow', 'deep')):
    radius = dtype(0.1)
    size = np.array([0.5, 0.3, 0.2], dtype=dtype)
    offsets = {'shallow': (0.43, 0.18, 0.05), 'deep': (0.11, -0.08, 0.06)}
    origins = np.tile(np.array([0.125, -0.25, 0.5], dtype=dtype), (len(ids), 1))
    rotations = np.tile(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=dtype), (len(ids), 1, 1))
    centers = origins + np.matvec(rotations, np.array([offsets[key] for key in ids], dtype=dtype))
    opt = Option(ccd_tolerance=dtype(1e-6))
    answers = [_c_answer(radius, size, center, origin, rotation, opt)
               for center, origin, rotation in zip(centers, origins, rotations, strict=True)]
    return MixedBatch(ids, radius, size, centers, origins, rotations, opt, answers)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('ids', [('shallow', 'deep'), ('deep', 'shallow')], ids=['original', 'reversed'])
def test_mixed_branches(dtype, ids):
    batch = mixed_batch(dtype, ids)
    by_id = dict(zip(batch.ids, batch.answers, strict=True))
    assert -batch.radius < by_id['shallow']['contact_dist'] < 0
    assert by_id['deep']['contact_dist'] < -batch.radius

    original = mixed_batch(dtype)
    for key, expected in zip(original.ids, original.answers, strict=True):
        for field, value in expected.items():
            np.testing.assert_array_equal(by_id[key][field], value, err_msg=f'{key}: {field}')

    row = batch.ids.index('shallow')
    take = slice(row, row + 1)
    valid, dist, pos, frame = contacts(batch.radius, batch.size, batch.sphere_pos[take],
                                       batch.ellipsoid_pos[take], batch.ellipsoid_mat[take], batch.opt)
    got = dict(ncon=valid, contact_dist=dist, contact_pos=pos, contact_frame=frame)
    want = {field: np.asarray(by_id['shallow'][field])[None] for field in got}
    assert_fields(got, want, 'narrowphase_sphere_ellipsoid', dtype=dtype)
