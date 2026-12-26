import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.cylinder_cylinder_contacts import cylinder_cylinder_contacts

SEGMENT = 'narrowphase_cylinder_cylinder'


def _compare(got, actual, want, reference, dtype):
    for fields, segment in [(('geom', 'pos', 'frame'), SEGMENT), (('dist',), SEGMENT + '@mpr')]:
        assert_fields({'contact_' + name: got[name][actual] for name in fields},
                      {'contact_' + name: want[name][reference] for name in fields}, segment, dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('shift', [(0, 0, 0), (-1, 0, 1)], ids=['original', 'translated'])
def test_offset_caps(monkeypatch, dtype, shift):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    model = mujoco.MjModel.from_xml_string('''<mujoco>
      <option><flag nativeccd="disable" multiccd="enable"/></option>
      <worldbody><geom type="cylinder" size=".2 .3"/>
        <body><freejoint/><geom type="cylinder" size=".17 .36"/></body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    pos = (np.array([[2, 0, 0], [2.02, .03, .55]]) + shift).astype(np.float32).astype(dtype)
    size = model.geom_size.astype(np.float32).astype(dtype)
    mat = np.eye(3, dtype=dtype)
    tolerance = dtype(np.float32(model.opt.ccd_tolerance))
    model.opt.ccd_tolerance = tolerance
    model.geom_size[:] = size
    model.geom_rbound[:] = np.linalg.norm(model.geom_size[:, :2], axis=1)
    data.geom_xpos[:] = pos
    data.geom_xmat[:] = mat.ravel()
    mujoco.mj_collision(model, data)
    want = mjref.contacts(model, data)

    mask, dist, points, frame = cylinder_cylinder_contacts(
        pos[0], mat, size[0], pos[1], mat, size[1], ccd_tolerance=tolerance,
        ccd_iterations=model.opt.ccd_iterations)
    assert mask.sum() == data.ncon == 3
    got = dict(dist=dist[mask], pos=points[mask], frame=frame[mask].reshape(-1, 9),
               geom=np.tile([0, 1], (data.ncon, 1)), includemargin=np.zeros(data.ncon))
    pairs, excused, problems = metrics.boundary_align(model, want, got, np.dtype(dtype).name)
    assert len(pairs) == data.ncon and not excused and not problems
    if dtype == np.float64:
        reference, actual = np.array(pairs).T
        _compare(got, actual, want, reference, dtype)
        return

    # Reverse the support-query order on the same rounded cylinders. The two
    # tilted cap queries are symmetric across the plane containing both axes.
    model.geom_size[:] = model.geom_size[::-1].copy()
    model.geom_rbound[:] = model.geom_rbound[::-1].copy()
    data.geom_xpos[:] = pos[::-1]
    mujoco.mj_collision(model, data)
    alternate = mjref.contacts(model, data)
    alternate['geom'] = (1 - alternate['geom'])[:, ::-1]
    alternate['frame'].reshape(-1, 3, 3)[:, ::2] *= -1
    matches, excused, problems = metrics.boundary_align(model, want, alternate, 'float64')
    assert len(matches) == len(pairs) and not excused and not problems
    other = dict(matches)

    baseline = pos[1].astype(np.float64) - pos[0]

    def side(point):
        offset = point.astype(np.float64) - pos[0]
        return np.sign(baseline[0] * offset[1] - baseline[1] * offset[0])

    for reference, actual in pairs:
        expected, index = want, reference
        tied = want['frame'][reference, :3] @ alternate['frame'][other[reference], :3] < 0
        if tied and side(got['pos'][actual]) != side(want['pos'][reference]):
            expected, index = alternate, other[reference]
            assert side(got['pos'][actual]) == side(expected['pos'][index])
        _compare(got, actual, expected, index, dtype)
