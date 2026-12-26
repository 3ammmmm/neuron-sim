"""Real MJCF pairs, with independent MuJoCo named-view state transfers."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.io.archive.archive_model_compat import check_model_compatibility, restore_compatible_state
from neuron_sim.io.checkpoint.state_archive import STATE_FIELDS


def _xml(reverse=False, motors=False, constraints=False):
    def ordered(items, flip):
        return "".join(items[::-1] if flip else items)

    bodies = [
        f'<body name="{name}"><joint name="{name}" type="{kind}"/><geom size=".1"/>'
        f'<site name="s{name}"/></body>'
        for name, kind in (("arm", "hinge"), ("ball", "ball"), ("rail", "slide"), ("base", "free"))
    ]
    bodies += ['<body name="red" mocap="true"/>', '<body name="blue" mocap="true"/>']
    drives = [
        '<general name="drive" joint="arm" dyntype="filter"/>',
        '<motor name="plain" joint="ball"/>',
        '<general name="other" joint="rail" dyntype="integrator"/>',
    ]
    links = ['<joint name="lock" joint1="arm"/>', '<joint name="stop" joint1="rail"/>']
    return (
        f'<mujoco><worldbody>{ordered(bodies, reverse)}</worldbody>'
        '<tendon><fixed name="cord"><joint joint="arm" coef="1"/></fixed></tendon>'
        f'<actuator>{ordered(drives, motors)}</actuator><equality>{ordered(links, constraints)}</equality>'
        '<sensor><jointpos name="read" joint="arm"/></sensor></mujoco>'
    )


def _model(xml):
    return loader.put_model(mujoco.MjModel.from_xml_string(xml))


def _reference(source, target, row):
    result = mujoco.MjData(target)
    result.time = row.time
    for index in range(target.njnt):
        joint = result.joint(index)
        old = row.joint(joint.name)
        for field in ("qpos", "qvel", "qacc_warmstart", "qfrc_applied"):
            getattr(joint, field)[:] = getattr(old, field)
    for index in range(target.nbody):
        body = result.body(index)
        body.xfrc_applied[:] = row.body(body.name).xfrc_applied
        slot = target.body_mocapid[index]
        if slot >= 0:
            old_slot = source.body_mocapid[source.body(body.name).id]
            result.mocap_pos[slot] = row.mocap_pos[old_slot]
            result.mocap_quat[slot] = row.mocap_quat[old_slot]
    for index in range(target.nactuator):
        drive = result.actuator(index)
        old = row.actuator(drive.name)
        drive.ctrl[:] = old.ctrl
        if target.actuator_actnum[index]:
            result.act[target.actuator_actadr[index]] = row.act[source.actuator_actadr[old.id]]
    for index in range(target.neq):
        name = target.equality(index).name
        result.eq_active[index] = row.eq_active[source.equality(name).id]
    return result


@pytest.mark.parametrize("dtype,nenv", [(np.float32, 7), (np.float64, 1), (np.float32, 129), (np.float64, 0)])
@pytest.mark.parametrize("order", [
    (False, False, False), (True, True, True), (False, True, False), (False, False, True),
])
def test_restore_by_object(dtype, nenv, order):
    source = mujoco.MjModel.from_xml_string(_xml())
    target = mujoco.MjModel.from_xml_string(_xml(*order))
    left, right = loader.put_model(source), loader.put_model(target)
    report = check_model_compatibility(left, right)
    assert report.status == ("mapped" if any(order) else "direct"), report.difference
    assert report.difference is None
    rows = []
    for env in range(nenv):
        row = mujoco.MjData(source)
        row.time = env + .25
        for number, field in enumerate(STATE_FIELDS):
            if field not in ("time", "eq_active"):
                array = getattr(row, field)
                array.flat[:] = np.arange(array.size) + number * 100 + env * 1000 + .125
        row.eq_active[:] = (env % 2, 1 - env % 2)
        rows.append(row)
    saved = loader.put_data(source, rows, left, dtype)
    current = loader.make_data(right, nenv, dtype)
    actual = restore_compatible_state(left, saved, right, current)
    expected = [_reference(source, target, row) for row in rows]
    for field in STATE_FIELDS:
        array = getattr(actual, field)
        assert array.flags.writeable and array.shape == getattr(current, field).shape
        assert not np.shares_memory(array, getattr(saved, field))
        assert not np.shares_memory(array, getattr(current, field))
        assert array.dtype == (np.bool_ if field == "eq_active" else dtype)
        if nenv:
            reference = np.asarray([getattr(row, field) for row in expected], dtype=array.dtype)
            assert array.shape == reference.shape and array.tobytes() == reference.tobytes(), field


@pytest.mark.parametrize("old,new,kind,name,field", [
    ('type="hinge"', 'type="slide"', "jnt", "arm", "jnt_type"),
    ('type="ball"', 'type="slide"', "jnt", "ball", "jnt_type"),
    ('type="hinge"', 'axis="1 0 0"', "jnt", "arm", "jnt_axis"),
    ('type="hinge"', 'pos=".1 0 0"', "jnt", "arm", "jnt_pos"),
    ('type="hinge"', 'ref="30"', "jnt", "arm", "qpos0"),
    ('name="red"', 'name="green"', "body", "green", "identity"),
    ('name="red" mocap="true"', 'name="red"', "body", "red", "mocap"),
    ('name="sarm"', 'name="tip"', "site", "tip", "identity"),
    ('name="drive" joint="arm"', 'name="drive" joint="rail"', "actuator", "drive", "actuator_trnid"),
    ('joint="arm" dyntype', 'tendon="cord" dyntype', "actuator", "drive", "actuator_trntype"),
    ('dyntype="filter"', 'dyntype="integrator"', "actuator", "drive", "actuator_dyntype"),
    ('joint1="arm"', 'joint1="rail"', "eq", "lock", "eq_obj1id"),
    ('joint1="arm"', 'joint1="arm" joint2="rail"', "eq", "lock", "eq_obj2id"),
    ('joint="arm" coef', 'joint="rail" coef', "tendon", "cord", "wrap"),
    ('name="read" joint="arm"', 'name="read" joint="rail"', "sensor", "read", "sensor_objid"),
    ('<jointpos', '<jointvel', "sensor", "read", "sensor_type"),
    ('<body name="red" mocap="true"/>', '', "body", "red", "identity"),
])
def test_reject_without_writes(old, new, kind, name, field):
    left, right = _model(_xml()), _model(_xml().replace(old, new))
    report = check_model_compatibility(left, right)
    assert report.status == "incompatible" and report.indices == {}
    diff = report.difference
    assert (diff.kind, diff.name, diff.field) == (kind, name, field)
    assert diff.source != diff.target
    saved, current = (loader.make_data(model, 2) for model in (left, right))
    current.time[:] = [2, 3]
    before = {key: value.tobytes() for key, value in vars(current).items() if isinstance(value, np.ndarray)}
    with pytest.raises(ValueError, match=field):
        restore_compatible_state(left, saved, right, current)
    for key, value in before.items():
        assert getattr(current, key).tobytes() == value


def test_parent_identity_not_numeric_slot():
    def tree(first, second):
        return _model(f'<mujoco><worldbody><body name="{first}"><body name="child"/></body>'
                      f'<body name="{second}"/></worldbody></mujoco>')

    report = check_model_compatibility(tree("one", "two"), tree("two", "one"))
    diff = report.difference
    assert (diff.name, diff.field, diff.source, diff.target) == ("child", "body_parentid", "one", "two")


@pytest.mark.parametrize("kind", ["body", "jnt", "actuator", "site", "eq"])
@pytest.mark.parametrize("side", [0, 1])
def test_duplicate_name_in_snapshot(kind, side):
    models = [_model(_xml()), _model(_xml())]
    field = f"name_{kind}adr"
    addresses = getattr(models[side], field).copy()
    addresses[-1] = addresses[-2]
    models[side] = replace(models[side], arrays={**models[side].arrays, field: addresses})
    report = check_model_compatibility(*models)
    assert report.status == "incompatible"
    assert (report.difference.kind, report.difference.field) == (kind, "duplicate")


def test_anonymous_cannot_infer_permutation():
    def anonymous(reverse):
        return _model(_xml(reverse).replace('name="drive"', '').replace('name="other"', ''))

    assert check_model_compatibility(anonymous(False), anonymous(False)).status == "direct"
    assert check_model_compatibility(anonymous(False), anonymous(True)).difference.field == "ambiguous"


@pytest.mark.parametrize("field", ["jnt_qposadr", "jnt_dofadr", "actuator_actadr", "actuator_ctrladr"])
def test_broken_block_layout(field):
    model = _model(_xml())
    addresses = getattr(model, field).copy()
    addresses[-1] -= 1
    broken = replace(model, arrays={**model.arrays, field: addresses})
    assert check_model_compatibility(model, broken).difference.field == field


def test_empty_world():
    left, right = _model('<mujoco/>'), _model('<mujoco/>')
    assert check_model_compatibility(left, right).status == "direct"
    saved = loader.make_data(left, 1)
    saved.time[:] = -0.0
    result = restore_compatible_state(left, saved, right, loader.make_data(right, 1))
    assert np.signbit(result.time).all() and result.qvel.shape == (1, 0)


def test_joint_order_on_same_body_changes_dof_chain():
    def pair(first, second):
        return _model(f'<mujoco><worldbody><body name="link"><joint name="{first}"/>'
                      f'<joint name="{second}"/><geom size=".1"/></body></worldbody></mujoco>')

    diff = check_model_compatibility(pair("one", "two"), pair("two", "one")).difference
    assert (diff.name, diff.field, diff.source, diff.target) == ("two", "dof_parentid", (("one", 0),), (None,))


def test_joint_moved_between_bodies():
    def pair(first, second):
        return _model(f'<mujoco><worldbody><body name="left"><joint name="{first}"/><geom size=".1"/></body>'
                      f'<body name="right"><joint name="{second}"/><geom size=".1"/></body></worldbody></mujoco>')

    diff = check_model_compatibility(pair("one", "two"), pair("two", "one")).difference
    assert (diff.name, diff.field, diff.source, diff.target) == ("two", "jnt_bodyid", "right", "left")


def test_site_transmission_second_reference():
    xml = _xml().replace('joint="ball"', 'site="sarm" refsite="srail"')
    diff = check_model_compatibility(_model(xml), _model(xml.replace('refsite="srail"', 'refsite="sball"'))).difference
    assert diff.field == "actuator_trnid"
    assert (diff.source, diff.target) == (("sarm", "srail"), ("sarm", "sball"))


@pytest.mark.parametrize("field", ["dof_bodyid", "dof_jntid", "name_jntadr"])
def test_bad_snapshot_reference(field):
    model = _model(_xml())
    values = getattr(model, field).copy()
    values[0] = -1
    broken = replace(model, arrays={**model.arrays, field: values})
    report = check_model_compatibility(broken, model)
    assert report.status == "incompatible" and report.difference.kind == "jnt"
    assert report.difference.field == ("name_address" if field == "name_jntadr" else field)


@pytest.mark.parametrize("problem", ["nenv", "dtype", "qpos"])
def test_state_contract(problem):
    model = _model(_xml())
    saved = loader.make_data(model, 1)
    current = loader.make_data(model, 2 if problem == "nenv" else 1, np.float32 if problem == "dtype" else np.float64)
    if problem == "qpos":
        saved = saved.replace(qpos=saved.qpos[:, :-1])
    current.time[:] = 7
    with pytest.raises(ValueError, match="incompatible"):
        restore_compatible_state(model, saved, model, current)
    assert np.all(current.time == 7)
