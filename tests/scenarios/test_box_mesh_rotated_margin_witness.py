"""C collision witnesses for the same box–tetrahedron pose at two input precisions."""


import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields

XML = """<mujoco>
  <asset><mesh name="tet" vertex="-1 -1 -1  -1 1 1  1 -1 1  1 1 -1"/></asset>
  <worldbody>
    <geom type="box" size="1 1 1" margin="0.03125"/>
    <body><freejoint/><geom type="mesh" mesh="tet"/></body>
  </worldbody>
</mujoco>"""
QPOS = [0.5316784193964307, 1.6453184059847366, 1.98011649641976, -0.2708390728221375,
        -0.8416565727897939, 0.38110387465051304, 0.2702225875809597]
SEGMENT = "narrowphase_box_mesh"


def _source():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    data.qpos[:] = QPOS
    mujoco.mj_kinematics(model, data)
    return model, data


def _geometry(model, data):
    return dict(geom_size=model.geom_size, geom_xpos=data.geom_xpos, geom_xmat=data.geom_xmat)


def _inputs(dtype):
    return {name: field.astype(dtype) for name, field in _geometry(*_source()).items()}


def _collision(model, data):
    mujoco.mj_collision(model, data)
    assert data.ncon == 1
    contact = data.contact
    np.testing.assert_array_equal(contact.geom, [[0, 1]])
    assert 0 < contact.dist[0] < contact.includemargin[0] == 1 / 32
    return dict(ncon=np.array(data.ncon), contact_geom=contact.geom.copy(), contact_dist=contact.dist.copy(),
                contact_pos=contact.pos.copy(), contact_frame=contact.frame.copy())


def _replay(inputs):
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    model.geom_size[:] = inputs['geom_size']
    data.geom_xpos[:] = inputs['geom_xpos']
    data.geom_xmat[:] = inputs['geom_xmat']
    for name, field in _geometry(model, data).items():
        np.testing.assert_array_equal(field, inputs[name].astype(np.float64), err_msg=name)
    return _collision(model, data)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_independent_replay(dtype):
    inputs = _inputs(dtype)
    model, data = _source()
    for name, field in _geometry(model, data).items():
        field[:] = field.astype(dtype)
        assert inputs[name].dtype == dtype, name
        np.testing.assert_array_equal(inputs[name], field, err_msg=name)
    record = _replay(inputs)
    reference = _collision(model, data)
    actual = {name: field.astype(dtype) if field.dtype.kind == 'f' else field for name, field in record.items()}
    assert_fields(actual, reference, SEGMENT, dtype=dtype)


def test_rounded_normal_provenance():
    record = _replay(_inputs(np.float32))
    assert_fields({'contact_frame': record['contact_frame'][0, :3].astype(np.float32)},
                  {'contact_frame': [0.27642799, 0.94362672, 0.18208836]}, SEGMENT, dtype=np.float32)
