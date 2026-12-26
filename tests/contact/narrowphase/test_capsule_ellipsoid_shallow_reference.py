import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.runtime.loader import make_data, put_model
from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.narrowphase_capsule_ellipsoid.reference import candidates

SEGMENT = 'narrowphase_capsule_ellipsoid'
FIELDS = ('cand_dist', 'cand_pos', 'cand_frame')
MODEL = '''<mujoco><default><geom contype="0" conaffinity="0"/></default><worldbody>
  <geom name="ell" type="ellipsoid" size=".15 .10 .06" euler="0 0 12"/>
  <geom name="floor" type="plane" size="1 1 .1" pos="0 0 -3"/>
  <geom name="guard" type="cylinder" size=".1 .2" pos="3 0 0"/>
  <body><freejoint/><geom name="cap" type="capsule" size=".08 .32"/></body>
</worldbody><contact><pair geom1="ell" geom2="cap"/><pair geom1="floor" geom2="cap"/>
  <pair geom1="cap" geom2="guard"/></contact></mujoco>'''


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('hits', [(True,), (False,), (False, True, False)], ids=['shallow', 'separated', 'mixed'])
def test_candidates(hits, dtype):
    ref = mujoco.MjModel.from_xml_string(MODEL)
    ref.geom_size[:] = ref.geom_size.astype(dtype)
    model = put_model(ref)
    layout = make_contact_layout(model)
    capsule, ellipsoid = (ref.geom(name).id for name in ('cap', 'ell'))
    ((pair_id, slot, width),) = layout.candidates[(*sorted((capsule, ellipsoid)), 3)]
    assert tuple(layout.pair_geom[pair_id]) == (capsule, ellipsoid)
    assert width == 1 and 0 < slot < layout.ncand - 1

    data = make_data(model, len(hits), dtype)
    records = []
    for env, hit in enumerate(hits):
        state = mujoco.MjData(ref)
        state.qpos[:3] = (.196 if hit else .50, .103, .073)
        mujoco.mj_kinematics(ref, state)
        data.geom_xpos[env] = state.geom_xpos
        data.geom_xmat[env] = state.geom_xmat.reshape(-1, 3, 3)
        state.geom_xpos[:] = data.geom_xpos[env]
        state.geom_xmat[:] = data.geom_xmat[env].reshape(-1, 9)
        mujoco.mj_collision(ref, state)
        assert state.ncon == int(hit)
        if hit:
            row = state.contact[0]
            assert tuple(row.geom) == (capsule, ellipsoid)
            assert -.01 < row.dist < 0
            records.append(dict(cand_dist=row.dist, cand_pos=row.pos.copy(), cand_frame=row.frame.reshape(3, 3).copy()))
        else:
            records.append(None)

    foreign = np.arange(layout.ncand) != slot
    guards = {}
    for field in FIELDS:
        values = getattr(data, field)
        values[:] = 11 + np.arange(values.size).reshape(values.shape)
        guards[field] = values[:, foreign].copy()
    result = candidates(model, data)
    for field in FIELDS:
        np.testing.assert_array_equal(getattr(result, field)[:, foreign], guards[field], err_msg=field)

    valid = result.cand_dist[:, slot] < ref.pair_margin[layout.pair_id[pair_id]]
    np.testing.assert_array_equal(valid, hits)
    for env, record in enumerate(records):
        actual = {field: getattr(result, field)[env, slot] for field in FIELDS}
        if valid[env]:
            assert_fields(actual, record, SEGMENT, dtype=dtype)
        else:
            np.testing.assert_equal(actual['cand_dist'], dtype(CONTACT_INACTIVE_DIST))
            np.testing.assert_array_equal(actual['cand_pos'], 0)
            np.testing.assert_array_equal(actual['cand_frame'], 0)
