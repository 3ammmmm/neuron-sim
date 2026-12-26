"""equality_violation against the equality rows MuJoCo writes for a connect, a weld and a joint equality."""

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.constraint.core.equality_violation.reference import equality_violation
from neuron_sim.errors import InvalidArgumentError, OutOfRangeError, ShapeError
from neuron_sim.types import ConstraintType, EqType

# Two free boxes pinned together, a free ball welded to the world with torquescale 2, a hinge held at a
# 0.3 rad offset and a connect that starts inactive. Equality ids: pin 0, glue 1, lock 2, off 3.
XML = '''<mujoco><option timestep=".002"/>
  <worldbody>
    <body name="a" pos="0 0 1"><freejoint name="a_free"/><geom type="box" size=".1 .05 .05" mass="1"/></body>
    <body name="b" pos=".3 0 1"><freejoint name="b_free"/><geom type="box" size=".1 .05 .05" mass="1"/></body>
    <body name="c" pos="0 .5 1"><freejoint name="c_free"/><geom type="sphere" size=".05" mass="1"/></body>
    <body name="d" pos="0 1 1"><joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 .2 0 0" size=".02" mass=".5"/></body>
  </worldbody>
  <equality>
    <connect name="pin" body1="a" body2="b" anchor=".15 0 0"/>
    <weld name="glue" body1="c" torquescale="2"/>
    <joint name="lock" joint1="hinge" polycoef=".3 0 0 0 0"/>
    <connect name="off" body1="c" body2="a" anchor="0 0 0" active="false"/>
  </equality>
</mujoco>'''
PIN, GLUE, LOCK, OFF = range(4)
ROWS = (3, 6, 1, 0)


def _quat(angle, axis):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.concatenate(([np.cos(angle / 2)], np.sin(angle / 2) * axis))


def solved():
    """Model and data after a few steps from a state that violates every active equality, then a forward."""
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    b = model.jnt_qposadr[model.joint('b_free').id]
    c = model.jnt_qposadr[model.joint('c_free').id]
    data.qpos[b:b + 3] += (.04, -.02, .03)
    data.qpos[c + 3:c + 7] = _quat(.4, (1, 2, 3))
    mujoco.mj_forward(model, data)
    for _ in range(5):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    return model, data


def batched(data):
    """MuJoCo's rows as one environment: (1, nefc) arrays with every row active."""
    nefc = data.nefc
    return (data.efc_pos[None, :nefc].copy(), data.efc_type[None, :nefc].astype(np.int32),
            data.efc_id[None, :nefc].astype(np.int32), np.ones((1, nefc), bool))


def _anchor(data, body, offset):
    return data.xpos[body] + data.xmat[body].reshape(3, 3) @ offset


def expected(model, data):
    """Position and rotation of each equality computed from MuJoCo's frames, not from its rows."""
    position, rotation = np.zeros(model.neq), np.zeros(model.neq)
    for eq in range(model.neq):
        if not data.eq_active[eq]:
            continue
        coef, obj1, obj2 = model.eq_data[eq], model.eq_obj1id[eq], model.eq_obj2id[eq]
        if model.eq_type[eq] == mujoco.mjtEq.mjEQ_CONNECT:
            position[eq] = np.linalg.norm(_anchor(data, obj1, coef[:3]) - _anchor(data, obj2, coef[3:6]))
        elif model.eq_type[eq] == mujoco.mjtEq.mjEQ_WELD:
            position[eq] = np.linalg.norm(_anchor(data, obj1, coef[3:6]) - _anchor(data, obj2, coef[:3]))
            quat1, inverse, relative = np.zeros(4), np.zeros(4), np.zeros(4)
            mujoco.mju_mulQuat(quat1, data.xquat[obj1], coef[6:10])
            mujoco.mju_negQuat(inverse, data.xquat[obj2])
            mujoco.mju_mulQuat(relative, inverse, quat1)
            rotation[eq] = coef[10] * np.linalg.norm(relative[1:])
        elif model.eq_type[eq] == mujoco.mjtEq.mjEQ_JOINT:
            address = model.jnt_qposadr[obj1]
            position[eq] = abs(data.qpos[address] - model.qpos0[address] - coef[0])
    return position, rotation


def test_layout_of_the_model():
    model, data = solved()
    assert tuple(model.eq_type) == (EqType.CONNECT, EqType.WELD, EqType.JOINT, EqType.CONNECT)
    assert not data.eq_active[OFF]
    assert model.eq_data[GLUE, 10] == 2
    assert int(ConstraintType.EQUALITY) == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)


def test_matches_mujoco():
    model, data = solved()
    result = equality_violation(*batched(data), model.eq_type)
    position, rotation = expected(model, data)
    assert set(result) == {'position', 'rotation', 'rows'}
    for name in ('position', 'rotation', 'rows'):
        assert result[name].shape == (1, model.neq), name
    assert result['rows'].dtype == np.int32
    assert result['position'].dtype == data.efc_pos.dtype
    np.testing.assert_array_equal(result['rows'][0], ROWS)
    np.testing.assert_allclose(result['position'][0], position, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(result['rotation'][0], rotation, rtol=1e-9, atol=1e-12)
    assert np.all(result['position'][0, [PIN, GLUE, LOCK]] > 1e-4)
    assert result['rotation'][0, GLUE] > 1e-3
    assert result['rotation'][0, PIN] == result['rotation'][0, LOCK] == 0


def test_rows_grouped_as_mujoco_wrote_them():
    model, data = solved()
    result = equality_violation(*batched(data), model.eq_type)
    for eq in (PIN, GLUE, LOCK):
        rows = data.efc_pos[(data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (data.efc_id == eq)]
        assert len(rows) == ROWS[eq]
        np.testing.assert_allclose(result['position'][0, eq], np.linalg.norm(rows[:3]), rtol=1e-12)
        if eq == GLUE:
            np.testing.assert_allclose(result['rotation'][0, eq], np.linalg.norm(rows[3:]), rtol=1e-12)


def test_inactive_rows_and_other_rows_are_left_out():
    """A fixed row layout: an environment where the weld rows are inactive reports 0 rows and 0 error there."""
    model, data = solved()
    efc_pos, efc_type, efc_id, efc_active = (np.repeat(array, 2, axis=0) for array in batched(data))
    weld = (efc_type[1] == ConstraintType.EQUALITY) & (efc_id[1] == GLUE)
    efc_active[1, weld] = False
    efc_pos[1, weld] = 99                               # a stale value in an inactive row is not read
    extra = np.zeros((2, 2), efc_pos.dtype) + 7         # rows of another kind with an equality's id
    efc_pos = np.concatenate((efc_pos, extra), axis=1)
    efc_type = np.concatenate((efc_type, np.full((2, 2), int(ConstraintType.LIMIT_JOINT), np.int32)), axis=1)
    efc_id = np.concatenate((efc_id, np.full((2, 2), PIN, np.int32)), axis=1)
    efc_active = np.concatenate((efc_active, np.ones((2, 2), bool)), axis=1)
    result = equality_violation(efc_pos, efc_type, efc_id, efc_active, model.eq_type)
    single = equality_violation(*batched(data), model.eq_type)
    for name in ('position', 'rotation', 'rows'):
        np.testing.assert_array_equal(result[name][0], single[name][0], err_msg=name)
    np.testing.assert_array_equal(result['rows'][1], (3, 0, 1, 0))
    assert result['position'][1, GLUE] == result['rotation'][1, GLUE] == 0
    np.testing.assert_array_equal(result['position'][1, [PIN, LOCK]], single['position'][0, [PIN, LOCK]])


def test_eq_ids_subset_in_the_order_given():
    model, data = solved()
    rows = batched(data)
    full = equality_violation(*rows, model.eq_type)
    chosen = [LOCK, PIN, LOCK]
    subset = equality_violation(*rows, model.eq_type, eq_ids=chosen)
    for name in ('position', 'rotation', 'rows'):
        np.testing.assert_array_equal(subset[name], full[name][:, chosen], err_msg=name)
    empty = equality_violation(*rows, model.eq_type, eq_ids=[])
    assert all(value.shape == (1, 0) for value in empty.values())


def test_no_rows():
    result = equality_violation(np.zeros((3, 0)), np.zeros((3, 0), np.int32), np.zeros((3, 0), np.int32),
                                np.zeros((3, 0), bool), np.array([EqType.CONNECT, EqType.JOINT], np.int32))
    np.testing.assert_array_equal(result['rows'], np.zeros((3, 2), np.int32))
    np.testing.assert_array_equal(result['position'], np.zeros((3, 2)))


def test_registered_reference():
    assert ops.reference('equality_violation') is equality_violation
    assert ops.get('equality_violation').topic == 'constraint'


def test_argument_errors():
    model, data = solved()
    efc_pos, efc_type, efc_id, efc_active = batched(data)
    with pytest.raises(ShapeError):
        equality_violation(efc_pos[0], efc_type, efc_id, efc_active, model.eq_type)
    with pytest.raises(ShapeError):
        equality_violation(efc_pos, efc_type[:, 1:], efc_id, efc_active, model.eq_type)
    with pytest.raises(ShapeError):
        equality_violation(efc_pos, efc_type, efc_id, efc_active, model.eq_type[None])
    with pytest.raises(ShapeError):
        equality_violation(efc_pos, efc_type, efc_id, efc_active, model.eq_type, eq_ids=[[0]])
    with pytest.raises(InvalidArgumentError):
        equality_violation(efc_pos, efc_type.astype(float), efc_id, efc_active, model.eq_type)
    with pytest.raises(InvalidArgumentError):
        equality_violation(efc_pos, efc_type, efc_id.astype(float), efc_active, model.eq_type)
    with pytest.raises(InvalidArgumentError):
        equality_violation(efc_pos, efc_type, efc_id, efc_active.astype(np.int32), model.eq_type)
    with pytest.raises(InvalidArgumentError):
        equality_violation(efc_pos.astype(np.int32), efc_type, efc_id, efc_active, model.eq_type)
    with pytest.raises(InvalidArgumentError):
        equality_violation(efc_pos, efc_type, efc_id, efc_active, model.eq_type, eq_ids=[0.0])
    with pytest.raises(InvalidArgumentError, match='DISTANCE'):
        equality_violation(efc_pos, efc_type, efc_id, efc_active, np.array([EqType.DISTANCE], np.int32))
    with pytest.raises(OutOfRangeError):
        equality_violation(efc_pos, efc_type, efc_id, efc_active, model.eq_type, eq_ids=[model.neq])
    with pytest.raises(OutOfRangeError):
        equality_violation(efc_pos, efc_type, efc_id, efc_active, model.eq_type, eq_ids=[-1])
