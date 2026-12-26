"""Native CCD contacts of a sphere against an ellipsoid, checked against MuJoCo C contacts.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.narrowphase.sphere_ellipsoid_contacts import contacts
from neuron_sim.types import DisableBit, Option
from tests.support.fixtures import assert_fields


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('offsets,counts,margin,iterations', [
    ([(0.8, 0, 0)], [0], 0, 35),
    ([(0.55, 0, 0), (0, -0.34, 0), (0, 0, 0.23)], [1, 1, 1], 0, 35),
    ([(0.43, 0.18, 0.05)], [1], 0, 35),
    ([(0, 0, -0.24), (0, 0.8, 0), (0.61, 0, 0), (0.43, 0.18, 0.05)], [1, 0, 1, 1], 0.02, 7),
    ([(0, 0, -0.24), (0.43, 0.18, 0.05)], [1, 0], 0, 1),
], ids=['separated', 'principal_axes', 'oblique', 'mixed', 'one_iteration'])
def test_c_contacts(dtype, offsets, counts, margin, iterations):
    radius = dtype(0.1)
    size = np.array([0.5, 0.3, 0.2], dtype=dtype)
    origin = np.array([0.125, -0.25, 0.5], dtype=dtype)
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=dtype)
    rotations = np.repeat(rotation[None], len(offsets), axis=0)
    rotations[1::2] = [[1, 0, 0], [0, 0.8, -0.6], [0, 0.6, 0.8]]
    origins = origin + np.arange(len(offsets), dtype=dtype)[:, None] * dtype(0.125)
    centers = origins + np.matvec(rotations, np.asarray(offsets, dtype=dtype))
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="ellipsoid" type="ellipsoid" size=".5 .3 .2" quat="1 0 0 1" pos=".125 -.25 .5"/>
      <body><freejoint/><geom name="sphere" type="sphere" size=".1"/></body>
      </worldbody><contact><pair geom1="sphere" geom2="ellipsoid"/></contact></mujoco>''')
    model.geom_size[0] = size
    model.geom_size[1, 0] = radius
    model.pair_margin[0] = dtype(margin)
    model.opt.ccd_iterations = iterations
    opt = Option(ccd_iterations=iterations, ccd_tolerance=dtype(model.opt.ccd_tolerance))
    model.opt.ccd_tolerance = opt.ccd_tolerance
    refs = {'contact_dist': [], 'contact_pos': [], 'contact_frame': []}
    ncon = []
    data = mujoco.MjData(model)
    for center, origin, rotation in zip(centers, origins, rotations, strict=True):
        data.qpos[:3] = center
        mujoco.mj_kinematics(model, data)
        data.geom_xpos[0] = origin
        data.geom_xmat[0] = rotation.ravel()
        mujoco.mj_collision(model, data)
        ncon.append(data.ncon)
        if data.ncon:
            contact = data.contact[0]
            np.testing.assert_array_equal(contact.geom, [1, 0])
            refs['contact_dist'].append(contact.dist)
            refs['contact_pos'].append(contact.pos.copy())
            refs['contact_frame'].append(contact.frame.reshape(3, 3).copy())
    np.testing.assert_array_equal(ncon, counts)
    valid, dist, pos, frame = contacts(radius, size, centers, origins, rotations, opt, margin)
    assert valid.dtype == np.bool_
    assert_fields({'ncon': valid}, {'ncon': ncon}, 'narrowphase_sphere_ellipsoid', dtype=dtype)
    assert dist.shape == valid.shape and pos.shape == centers.shape and frame.shape == (len(valid), 3, 3)
    if any(ncon):
        fields = dict(zip(refs, (dist[valid], pos[valid], frame[valid]), strict=True))
        assert_fields(fields, refs, 'narrowphase_sphere_ellipsoid', dtype=dtype)


@pytest.mark.parametrize('flags,offset,message', [(DisableBit.NATIVECCD, 0.55, 'libccd'), (0, 0.0, 'EPA')])
def test_unsupported_paths(flags, offset, message):
    with pytest.raises(NotImplementedError, match=message):
        contacts(0.1, [0.5, 0.3, 0.2], np.array([[offset, 0, 0]]), np.zeros((1, 3)),
                 np.eye(3)[None], Option(disableflags=flags))
