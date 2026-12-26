import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.capsule_ellipsoid_contacts import contacts

MODEL = """<mujoco><worldbody>
  <body><freejoint/><geom type="capsule" size=".08 .32"/></body>
  <body><freejoint/><geom type="ellipsoid" size=".15 .10 .06"/></body>
</worldbody></mujoco>"""

IDENTITY = (1, 0, 0, 0)
CASES = {
    'middle': ((.207, .009, .11), IDENTITY, IDENTITY, 1),
    'upper': ((.05, .01, .435), IDENTITY, IDENTITY, 1),
    'lower': ((.04, .015, -.424), IDENTITY, IDENTITY, 1),
    'rotated': ((.14, .01, .23), (.96, .21, .15, -.09), (.83, .1, -.4, .25), 1),
    'separated': ((.41, .02, .11), IDENTITY, IDENTITY, 0),
    'deep': ((.085, .046, .07), IDENTITY, (.96, .21, .15, -.09), 1),
}


def compare(names, dtype):
    model = mujoco.MjModel.from_xml_string(MODEL)
    model.geom_size[:] = model.geom_size.astype(dtype)
    poses, rotations, counts, records = [], [], [], []
    for name in names:
        offset, capsule_quat, ellipsoid_quat, expected = CASES[name]
        data = mujoco.MjData(model)
        data.qpos[:3] = (.02, -.014, .031)
        data.qpos[7:10] = data.qpos[:3] + offset
        data.qpos[3:7] = capsule_quat / np.linalg.norm(capsule_quat)
        data.qpos[10:14] = ellipsoid_quat / np.linalg.norm(ellipsoid_quat)
        mujoco.mj_kinematics(model, data)
        data.geom_xpos[:] = data.geom_xpos.astype(dtype)
        data.geom_xmat[:] = data.geom_xmat.astype(dtype)
        mujoco.mj_collision(model, data)
        assert data.ncon == expected, name
        poses.append(data.geom_xpos.copy())
        rotations.append(data.geom_xmat.reshape(-1, 3, 3).copy())
        counts.append(data.ncon)
        for contact in data.contact:
            assert tuple(contact.geom) == (0, 1)
            records.append((contact.dist, contact.pos.copy(), contact.frame.reshape(3, 3).copy()))

    poses, rotations, sizes = (np.asarray(value, dtype=dtype) for value in (poses, rotations, model.geom_size))
    valid, dist, pos, frame = contacts(poses[:, 0], rotations[:, 0], sizes[0],
                                       poses[:, 1], rotations[:, 1], sizes[1])
    assert valid.dtype == np.bool_
    fields = dict(ncon=valid, contact_dist=dist[valid], contact_pos=pos[valid], contact_frame=frame[valid])
    reference = dict(ncon=counts, contact_dist=np.array([row[0] for row in records]),
                     contact_pos=np.array([row[1] for row in records]).reshape(-1, 3),
                     contact_frame=np.array([row[2] for row in records]).reshape(-1, 3, 3))
    assert_fields(fields, reference, 'narrowphase_capsule_ellipsoid', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('name', CASES)
def test_pair(name, dtype):
    compare([name], dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_mixed_batch(dtype):
    compare(['lower', 'deep', 'separated', 'upper', 'middle', 'rotated', 'separated'], dtype)
