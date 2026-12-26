import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.cylinder_cylinder_contacts import cylinder_cylinder_contacts
from tests.contact.narrowphase.test_cylinder_offset_caps_frame import test_offset_caps as check_offset_caps

SEGMENT = 'narrowphase_cylinder_cylinder'
SCENE = '''<mujoco>
  <option ccd_tolerance="1e-6" ccd_iterations="35"><flag nativeccd="disable" multiccd="enable"/></option>
  <worldbody><geom type="cylinder" size=".2 .3"/>
    <body><freejoint/><geom type="cylinder" size=".17 .36"/></body>
  </worldbody></mujoco>'''


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('separated', [False, True], ids=['spread-side', 'separated'])
def test_side(monkeypatch, dtype, separated):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    model = mujoco.MjModel.from_xml_string(SCENE)
    size = model.geom_size.astype(dtype)
    model.geom_size[:] = size
    model.geom_rbound[:] = np.linalg.norm(model.geom_size[:, :2], axis=1)
    model.opt.ccd_tolerance = dtype(model.opt.ccd_tolerance)
    data = mujoco.MjData(model)
    centers = np.array([[16384, 0, 0], [0, 0, 0], [-16384, 0, 0]], dtype=dtype)
    mat = np.tile(np.eye(3, dtype=dtype), (len(centers), 1, 1))
    mat[1] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    other_mat = mat.copy()
    other_mat[2, :, 1:] *= -1
    other = centers + mat @ np.array([.5 if separated else .25, 0, .3], dtype=dtype)
    valid, dist, points, frames = cylinder_cylinder_contacts(
        centers, mat, size[0], other, other_mat, size[1], ccd_tolerance=dtype(model.opt.ccd_tolerance),
        ccd_iterations=model.opt.ccd_iterations)
    assert valid.dtype == np.bool_ and valid.shape == (len(centers), 5)
    for field in (dist, points, frames):
        assert field.dtype == dtype and not field[~valid].any()

    for env, mask in enumerate(valid):
        data.geom_xpos[:] = centers[env], other[env]
        data.geom_xmat[:] = mat[env].ravel(), other_mat[env].ravel()
        mujoco.mj_collision(model, data)
        want = mjref.contacts(model, data)
        count = int(mask.sum())
        assert count == data.ncon == (0 if separated else 3)
        got = dict(dist=dist[env, mask], pos=points[env, mask], frame=frames[env, mask].reshape(count, 9),
                   geom=np.tile([0, 1], (count, 1)), includemargin=np.zeros(count))
        pairs, excused, problems = metrics.boundary_align(model, want, got, np.dtype(dtype).name)
        assert len(pairs) == count and not excused and not problems
        if separated:
            continue
        if dtype == np.float64:
            assert pairs == [(index, index) for index in range(count)]
        for records in (want, got):
            gaps = np.diff(np.sort(records['pos'] @ mat[env, :, 2]))
            assert np.all(gaps > 0.05 * min(model.geom_rbound))
        reference, actual = np.array(pairs).T
        assert_fields({'contact_dist': got['dist'][actual]}, {'contact_dist': want['dist'][reference]},
                      SEGMENT + '@mpr', dtype=dtype)
        for field in ('pos', 'frame'):
            assert_fields({'contact_' + field: got[field][actual]}, {'contact_' + field: want[field][reference]},
                          SEGMENT, dtype=dtype)
        assert_fields({'contact_pos': got['pos'][actual] - centers[env]},
                      {'contact_pos': want['pos'][reference] - centers[env]}, SEGMENT, dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_eccentric_caps(monkeypatch, dtype):
    check_offset_caps(monkeypatch, dtype, (0, 0, 0))
