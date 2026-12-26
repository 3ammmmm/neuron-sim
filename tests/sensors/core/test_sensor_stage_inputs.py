"""Forward sensor dependencies checked against MJCF declarations and kernel ports."""

from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim import ops
from neuron_sim.runtime import loader, plan
from neuron_sim.sensors.core.sensor_stage_inputs import build
from neuron_sim.types import ObjType, SensorType

MODELS = neuron_sim.asset()
FLOOR = '<geom type="plane" size="1 1 .1"/>'
PAIR = 'objtype="site" objname="target" reftype="site" refname="reference"'
MIXED = f"""
    <torque site="target"/><framelinvel {PAIR}/><jointpos joint="hinge"/>
    <actuatorfrc actuator="drive"/><framequat {PAIR}/><jointvel joint="hinge"/>
    <accelerometer site="target"/><subtreeangmom body="base"/><clock/>
    <contact data="force"/><actuatorvel actuator="drive"/><actuatorpos actuator="drive"/>
"""


def _model(sensors, *, floor=False, disabled=False, motor=False):
    flag = '<flag sensor="disable"/>' if disabled else ''
    actuator = '<motor name="drive" joint="hinge"/>' if motor else ''
    raw = mujoco.MjModel.from_xml_string(f"""<mujoco>
      <option>{flag}</option><worldbody>{FLOOR if floor else ''}
        <site name="fixed"/>
        <body name="base"><joint name="hinge"/><geom size=".1"/>
          <site name="reference" pos=".2 0 0"/><site name="other"/>
          <body><joint axis="1 0 0"/><geom name="tip" size=".05"/>
            <site name="target" pos="0 .1 0"/></body>
        </body>
      </worldbody><actuator>{actuator}</actuator><sensor>{sensors}</sensor></mujoco>""")
    return loader.put_model(raw).cast(np.float32)


def _edges(entry):
    return dict(zip(entry.fields, entry.producers, strict=True))


def _check_ports(model, stages):
    steps = plan.forward_steps(plan.build_plan(model))
    assert tuple(stage.stage for stage in stages) == ("position", "velocity", "acceleration")
    for need, stage in enumerate(stages, 1):
        expected = [step.name for step in steps if step.stage == stage.stage and
                    (step.group == "sensors" or step.name == "rne_postconstraint")]
        assert [entry.segment for entry in stage.entries] == expected
        rows = [sensor for entry in stage.entries for sensor in entry.sensors]
        assert sorted(sensor.sensor_id for sensor in rows) == np.flatnonzero(model.sensor_needstage == need).tolist()
        for entry in stage.entries:
            module = ops.locate(entry.segment, "kernel")
            assert entry.fields == tuple(name for name in module.build(model).input_names if name != "sensordata")
            for sensor in entry.sensors:
                index = sensor.sensor_id
                assert sensor.sensor_type in module.BINDING.sensor_types
                assert sensor.sensor_type == model.sensor_type[index]
                assert (sensor.objtype, sensor.objid) == (model.sensor_objtype[index], model.sensor_objid[index])
                assert (sensor.reftype, sensor.refid) == (model.sensor_reftype[index], model.sensor_refid[index])


@pytest.mark.simulator
@pytest.mark.parametrize("path", ["quadruped/quadruped.xml", "actuator/tendon_force_clamp.xml"])
def test_real_model_ports(path):
    raw = mujoco.MjModel.from_xml_path(str(MODELS / path))
    model = loader.put_model(raw)
    _check_ports(model, build(model))


@pytest.mark.parametrize(("sensors", "disabled"), [("", False), (MIXED, True)])
def test_empty_stages(sensors, disabled):
    stages = build(_model(sensors, disabled=disabled, motor=True))
    assert [stage.entries for stage in stages] == [(), (), ()]


@pytest.mark.simulator
@pytest.mark.parametrize(("xml", "index", "fields"), [
    ('<clock/><jointpos joint="hinge"/>', 0, {"qpos": None, "time": None}),
    ('<jointvel joint="hinge"/>', 1, {"qvel": None}),
    ('<subtreecom body="base"/>', 0, {"subtree_com": "com_pos"}),
    ('<subtreelinvel body="base"/>', 1, {"subtree_linvel": "subtree_vel"}),
    ('<gyro site="fixed"/>', 1, {"site_xmat": "kinematics"}),
    ('<jointactuatorfrc joint="hinge"/>', 2, {"qfrc_actuator": "actuation"}),
])
def test_single_stage(xml, index, fields):
    model = _model(xml, motor=True)
    stages = build(model)
    _check_ports(model, stages)
    assert [number for number, stage in enumerate(stages) if stage.entries] == [index]
    entry, = stages[index].entries
    assert _edges(entry) == fields


@pytest.mark.simulator
def test_mixed_forward_order_and_loads():
    model = _model(MIXED, floor=True, motor=True)
    stages = build(model)
    _check_ports(model, stages)
    position, velocity, acceleration = stages
    assert _edges(position.entries[0]) == {"qpos": None, "time": None, "actuator_length": "transmission"}
    assert _edges(velocity.entries[0]) == {
        "qvel": None, "subtree_angmom": "subtree_vel", "actuator_velocity": "velocity",
    }
    post, scalar, frame, contact = acceleration.entries
    assert _edges(post)["qacc"] == _edges(post)["efc_force"] == "newton_islands"
    assert _edges(post)["xfrc_applied"] is _edges(post)["contact_adhesion"] is None
    assert _edges(post)["contact_geom"] == "contact_assemble"
    assert _edges(scalar) == {"actuator_force": "actuation"}
    assert _edges(frame)["cfrc_int"] == _edges(frame)["cacc"] == "rne_postconstraint"
    assert _edges(contact)["efc_active"] == "constraint_assemble"
    assert _edges(contact)["efc_force"] == "newton_islands"
    assert "sensordata" not in acceleration.fields


@pytest.mark.simulator
def test_unconstrained_force_uses_copy_not_solver():
    post, force = build(_model('<force site="target"/>'))[2].entries
    assert _edges(post)["qacc"] == "qacc <- qacc_smooth"
    assert "efc_force" not in post.fields
    assert _edges(force) == {"cfrc_int": "rne_postconstraint", "site_xmat": "kinematics"}


@pytest.mark.simulator
def test_spatial_tendon_path():
    raw = mujoco.MjModel.from_xml_string('''<mujoco>
      <worldbody><site name="anchor" pos="1 0 0"/>
        <body><joint/><geom size=".1"/><site name="end" pos="0 .2 0"/></body>
      </worldbody>
      <tendon><spatial name="line" armature=".1"><site site="anchor"/><site site="end"/></spatial></tendon>
      <actuator><motor tendon="line"/></actuator>
      <sensor><tendonpos tendon="line"/><tendonvel tendon="line"/><force site="end"/></sensor>
    </mujoco>''')
    model = loader.put_model(raw)
    stages = build(model)
    _check_ports(model, stages)
    position, velocity, acceleration = stages
    assert position.fields == ("ten_length",)
    assert velocity.fields == ("ten_velocity",)
    post = _edges(acceleration.entries[0])
    for field in ("ten_length", "ten_J", "ten_wrapadr", "ten_wrapnum", "wrap_obj", "wrap_xpos"):
        assert post[field] == "tendon"
    assert post["ten_velocity"] == "velocity"
    assert post["actuator_force"] == "actuation"


@pytest.mark.simulator
@pytest.mark.parametrize("reference", ["reference", "other"])
def test_moving_reference_identity(reference):
    pair = PAIR.replace('refname="reference"', f'refname="{reference}"')
    position, velocity, acceleration = build(_model(f'<framepos {pair}/><framelinvel {pair}/>'))
    assert not acceleration.entries
    for stage in (position, velocity):
        sensor, = stage.entries[0].sensors
        assert (sensor.objtype, sensor.objid) == (ObjType.SITE, 3)
        assert (sensor.reftype, sensor.refid) == (ObjType.SITE, 1 if reference == "reference" else 2)
    assert _edges(velocity.entries[0]) == {"cvel": "com_vel", "subtree_com": "com_pos",
                                          "site_xpos": "kinematics", "site_xmat": "kinematics"}


@pytest.mark.simulator
def test_different_reference_kind():
    model = _model('<framelinvel objtype="site" objname="target" reftype="body" refname="base"/>')
    entry, = build(model)[1].entries
    assert entry.sensors[0].reftype == ObjType.BODY
    assert set(entry.fields) == {"xipos", "ximat", "site_xpos", "cvel", "subtree_com"}


@pytest.mark.simulator
def test_contact_stage_isolation():
    xml = '<contact data="force"/><contact data="dist"/><contact data="linvel"/>'
    model = _model(xml, floor=True)
    stages = build(model)
    geometry = ("contact_cand", "contact_geom", "contact_dist", "contact_pos", "contact_frame")
    for stage, index, data, extra in zip(stages, (1, 2, 0), ("dist", "linvel", "force"),
                                        ((), ("cvel", "subtree_com"), ("contact_friction", "efc_active", "efc_force")),
                                        strict=True):
        entry, = stage.entries
        sensor, = entry.sensors
        assert (sensor.sensor_id, sensor.sensor_type) == (index, SensorType.CONTACT)
        assert entry.fields == geometry + extra
        single = _model(f'<contact data="{data}"/>', floor=True)
        kernel = ops.locate("sensor_contact", "kernel").build(single)
        assert kernel.input_names == ("sensordata", *entry.fields)
    assert build(model) == stages


@pytest.mark.simulator
def test_contact_without_candidates():
    entry, = build(_model('<contact data="force"/>'))[2].entries
    assert entry.segment == "sensor_contact" and not entry.fields


@pytest.mark.simulator
def test_site_filtered_contact():
    model = _model('<contact data="dist" site="fixed"/>', floor=True)
    stages = build(model)
    _check_ports(model, stages)
    entry, = stages[0].entries
    assert _edges(entry)["site_xpos"] == _edges(entry)["site_xmat"] == "kinematics"
    assert "efc_force" not in entry.fields


@pytest.mark.simulator
@pytest.mark.parametrize("missing", ["sensor_acc_frame", "rne_postconstraint", "com_vel"])
def test_missing_step(monkeypatch, missing):
    model = _model('<accelerometer site="target"/>')
    schedule = plan.build_plan(model)
    schedule.steps[:] = [step for step in schedule.steps if step.name != missing]
    monkeypatch.setattr(plan, "build_plan", lambda model: schedule)
    with pytest.raises(ValueError, match="missing sensor steps|no preceding producer"):
        build(model)


@pytest.mark.simulator
@pytest.mark.parametrize("field", ["qvel", "cvel", "qacc"])
def test_future_input(monkeypatch, field):
    from neuron_sim.sensors.core.sensor_pos_scalar import kernel as sensor_pos_scalar
    model = _model('<clock/>')
    schedule = plan.build_plan(model)
    schedule.steps.insert(2, plan.Step("segment", "com_vel", "position", "position"))
    monkeypatch.setattr(plan, "build_plan", lambda model: schedule)
    monkeypatch.setattr(sensor_pos_scalar, "build", lambda model: SimpleNamespace(input_names=("time", field)))
    with pytest.raises(ValueError, match=field):
        build(model)


def test_misplaced_declaration():
    model = _model('<jointvel joint="hinge"/>')
    broken = replace(model, arrays={**model.arrays, "sensor_needstage": np.array([1])})
    with pytest.raises(ValueError, match="JOINTVEL"):
        build(broken)
