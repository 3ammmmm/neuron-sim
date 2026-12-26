import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields


def snapshot(center_y, dtype):
    def vector(*values):
        return ' '.join(format(float(dtype(value)), '.17g') for value in values)

    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
        <geom name="cylinder" type="cylinder" pos="{vector(0, .25, 0)}" size="{vector(.2975, .45)}"/>
        <body pos="{vector(0, center_y, .042)}"><freejoint/>
          <geom name="ellipsoid" type="ellipsoid" size="{vector(.238, .22, .16)}"/>
        </body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    inputs = {}
    for name in ('ellipsoid', 'cylinder'):
        geom = data.geom(name)
        inputs[name, 'xpos'] = geom.xpos.copy()
        inputs[name, 'xmat'] = geom.xmat.copy()
        inputs[name, 'size'] = model.geom(name).size.copy()
    contacts = data.contact
    return inputs, dict(ncon=data.ncon, contact_geom=contacts.geom.copy(), contact_dist=contacts.dist.copy(),
                        contact_pos=contacts.pos.copy(), contact_frame=contacts.frame.copy())


def pair(dtype):
    return snapshot(.25 - 1e-9, dtype), snapshot(.25 + 1e-9, dtype)


def test_original_contacts_require_different_frames():
    (_, lower), (_, upper) = pair(np.float64)
    for record in (lower, upper):
        assert record['ncon'] == 1
        np.testing.assert_array_equal(record['contact_geom'], [[1, 0]])
        assert np.isfinite(record['contact_dist']).all() and np.isfinite(record['contact_pos']).all()
    normal_y = [record['contact_frame'][0, 1] for record in (lower, upper)]
    assert normal_y[0] * normal_y[1] < 0
    for reference in normal_y:
        with pytest.raises(AssertionError, match='contact_frame:'):
            assert_fields({'contact_frame': np.float32(0)}, {'contact_frame': reference},
                          'narrowphase_ellipsoid_cylinder', dtype=np.float32)


def test_six_inputs_collide_in_float32():
    (lower, _), (upper, _) = pair(np.float64)
    assert lower['ellipsoid', 'xpos'][1] == .25 - 1e-9
    assert upper['ellipsoid', 'xpos'][1] == .25 + 1e-9
    for key in lower:
        np.testing.assert_array_equal(lower[key].astype(np.float32), upper[key].astype(np.float32), err_msg=str(key))


def test_rebuilt_rounded_models_match_exactly():
    (lower, lower_record), (upper, upper_record) = pair(np.float32)
    for (original, _), rebuilt in zip(pair(np.float64), (lower, upper), strict=True):
        for key in original:
            np.testing.assert_array_equal(rebuilt[key], original[key].astype(np.float32), err_msg=str(key))
    assert lower_record['ncon'] == 1
    for key in lower_record:
        np.testing.assert_array_equal(lower_record[key], upper_record[key], err_msg=key)
