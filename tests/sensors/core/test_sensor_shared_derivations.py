"""Hand-enumerated producer traces for declared MuJoCo sensors."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader, plan
from neuron_sim.sensors.core.sensor_shared_derivations import Sources, build, resolve
from neuron_sim.types import DisableBit

TARGET = 'objtype="site" objname="target"'
PAIR = f'{TARGET} reftype="site" refname="left"'
OTHER = f'{TARGET} reftype="site" refname="right"'
CURRENT = Sources(11, 22, 33, actuation=44)


def compile_model(sensors):
    return mujoco.MjModel.from_xml_string(f"""<mujoco>
      <option integrator="RK4"/>
      <worldbody>
        <body name="arm"><joint name="hinge"/><geom name="ball" size=".1"/>
          <site name="target"/><site name="second" pos=".1 0 0"/></body>
        <body><joint/><geom size=".2"/><site name="left"/><site name="right"/></body>
        <site name="fixed"/><camera name="eye"/>
      </worldbody>
      <actuator><motor name="drive" joint="hinge"/></actuator>
      <sensor>{sensors}</sensor>
    </mujoco>""")


@pytest.fixture(scope="module")
def scene():
    return compile_model(f"""
      <framepos {PAIR}/><frameangvel {PAIR}/><force site="target"/>
      <framepos {OTHER}/><framequat {PAIR}/><framelinvel {PAIR}/>
      <framepos {PAIR} cutoff=".2"/><frameangvel {OTHER}/>
      <gyro site="target"/><velocimeter site="target"/>
      <framelinacc {TARGET}/><accelerometer site="target"/>
      <frameangacc {TARGET}/><torque site="target"/>
      <framepos {TARGET}/><framepos objtype="site" objname="second"/>
      <framexaxis {PAIR}/><force site="second"/>
    """)


@pytest.fixture(scope="module")
def requests(scene):
    return build(loader.put_model(scene))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_every_read(scene, dtype):
    position, velocity, solved = (11,), (11, 22), (11, 22, 33)
    expected = [
        (0, "pose", position, 0), (3, "pose", position, 1), (4, "pose", position, 0),
        (6, "pose", position, 0), (14, "pose", position, 4), (15, "pose", position, 5),
        (16, "pose", position, 0),
        (1, "motion", velocity, 7), (5, "motion", velocity, 7), (5, "separation", position, 9),
        (7, "motion", velocity, 10), (8, "motion", velocity, 11), (8, "basis", position, 12),
        (9, "motion", velocity, 11), (9, "basis", position, 12),
        (2, "wrench", solved, 15), (2, "basis", position, 16), (10, "acceleration", solved, 17),
        (10, "linear_acceleration", solved, 18), (11, "acceleration", solved, 17),
        (11, "linear_acceleration", solved, 18), (11, "basis", position, 16),
        (12, "acceleration", solved, 17), (13, "wrench", solved, 15), (13, "offset", position, 24),
        (13, "basis", position, 16), (17, "wrench", solved, 26), (17, "basis", position, 27),
    ]
    model = loader.put_model(scene).cast(dtype)
    trace = resolve((request, CURRENT) for request in build(model))
    assert len(trace) == len(expected)
    for index, (sensor, quantity, versions, producer) in enumerate(expected):
        read = trace[index]
        key = read.request.derivation
        assert (read.request.sensor_id, key.quantity, read.versions, read.producer) == (
            sensor, quantity, versions, producer)
        assert read.refresh == (producer == index)
        assert key.stage == {1: "position", 2: "velocity", 3: "acceleration"}[scene.sensor_needstage[sensor]]
        assert key.obj == (scene.sensor_objtype[sensor], scene.sensor_objid[sensor])
        assert key.ref == (scene.sensor_reftype[sensor], scene.sensor_refid[sensor])
        assert "sensordata" not in key.inputs


@pytest.mark.parametrize(("quantity", "inputs"), [
    ("pose", {"site_xpos", "site_xmat", "xquat"}),
    ("motion", {"cvel", "subtree_com", "site_xpos", "site_xmat"}),
    ("separation", {"site_xpos"}), ("acceleration", {"cacc"}),
    ("linear_acceleration", {"cacc", "cvel", "subtree_com", "site_xpos"}),
    ("wrench", {"cfrc_int"}), ("offset", {"site_xpos", "subtree_com"}), ("basis", {"site_xmat"}),
])
def test_inputs(requests, quantity, inputs):
    key = next(item.derivation for item in requests if item.derivation.quantity == quantity)
    assert set(key.inputs) == inputs


@pytest.mark.parametrize(("quantity", "expected"), [
    ("pose", [(11,), (11,), (11,), (12,), (11,)]),
    ("motion", [(11, 22), (11, 22), (11, 23), (12, 23), (11, 22)]),
    ("acceleration", [(11, 22, 33), (11, 22, 34), (11, 23, 34), (12, 23, 34), (11, 22, 33)]),
    ("wrench", [(11, 22, 33), (11, 22, 34), (11, 23, 34), (12, 23, 34), (11, 22, 33)]),
])
def test_each_source_change(requests, quantity, expected):
    item = next(item for item in requests if item.derivation.quantity == quantity)
    states = [CURRENT, Sources(11, 22, 34), Sources(11, 23, 34), Sources(12, 23, 34), CURRENT]
    trace = resolve((item, state) for state in states for _ in range(2))
    producer = 0
    for index, versions in enumerate(expected):
        if index and versions != expected[index - 1]:
            producer = index * 2
        for offset in (0, 1):
            read = trace[2 * index + offset]
            assert (read.versions, read.producer, read.refresh) == (versions, producer, producer == 2 * index + offset)


def test_change_between_consumers_invalidates_old_resident(requests):
    force = next(item for item in requests if item.sensor_id == 2 and item.derivation.quantity == "wrench")
    basis = next(item for item in requests if item.sensor_id == 2 and item.derivation.quantity == "basis")
    trace = resolve([(force, CURRENT), (basis, CURRENT), (basis, Sources(11, 22, 34)), (force, CURRENT)])
    assert [read.producer for read in trace] == [0, 1, 1, 3]


def test_stage_reentry(requests):
    bases = {item.derivation.stage: item for item in requests if item.derivation.quantity == "basis"
             and item.sensor_id in (8, 2)}
    trace = resolve((bases[stage], CURRENT) for stage in ("velocity", "acceleration", "velocity"))
    assert [read.producer for read in trace] == [0, 1, 2]


@pytest.mark.parametrize("quantity", ["pose", "motion", "acceleration", "wrench"])
def test_intermediate_cannot_seed_or_hit(requests, quantity):
    item = next(item for item in requests if item.derivation.quantity == quantity)
    trial = replace(CURRENT, intermediate=True)
    for prefix in ([], [(item, CURRENT)]):
        with pytest.raises(ValueError, match="intermediate"):
            resolve([*prefix, (item, trial)])


@pytest.mark.parametrize(("quantity", "state"), [
    ("motion", Sources(11)), ("acceleration", Sources(11, 22)), ("wrench", Sources(11, None, 33)),
])
def test_missing_sources(requests, quantity, state):
    item = next(item for item in requests if item.derivation.quantity == quantity)
    with pytest.raises(ValueError, match="missing"):
        resolve([(item, CURRENT), (item, state)])


def test_typed_frames_and_world():
    scene = compile_model('''<framepos objtype="body" objname="arm"/>
      <framepos objtype="xbody" objname="arm"/>
      <framepos objtype="site" objname="second"/>
      <framepos objtype="site" objname="second" reftype="xbody" refname="world"/>
      <framepos objtype="site" objname="second" reftype="body" refname="world"/>''')
    trace = resolve((item, CURRENT) for item in build(loader.put_model(scene)))
    assert [read.producer for read in trace] == [0, 1, 2, 3, 4]
    assert "xipos" in trace[0].request.derivation.inputs
    assert "xpos" in trace[1].request.derivation.inputs


def test_contact_needstage_and_dependencies():
    scene = compile_model('<contact data="force"/><contact data="found"/><contact data="linvel"/>')
    trace = resolve((item, CURRENT) for item in build(loader.put_model(scene)))
    assert [(read.request.sensor_id, read.request.derivation.quantity, read.versions, read.producer)
            for read in trace] == [
        (1, "contact_match", (11,), 0), (2, "contact_match", (11,), 1),
        (2, "contact_motion", (11, 22), 2), (0, "contact_match", (11,), 3),
        (0, "contact_wrench", (11, 22, 33), 4),
    ]
    assert "efc_force" in trace[-1].request.derivation.inputs


def test_scalars_use_actuation_not_postconstraint():
    scene = compile_model('''<jointpos joint="hinge"/><jointvel joint="hinge"/>
      <jointpos joint="hinge" cutoff=".5"/><actuatorfrc actuator="drive"/>''')
    items = build(loader.put_model(scene))
    trace = resolve([*((item, CURRENT) for item in items), (items[-1], replace(CURRENT, postconstraint=100)),
                     (items[-1], replace(CURRENT, actuation=101))])
    assert [(read.request.derivation.inputs, read.producer, read.versions) for read in trace] == [
        (("qpos",), 0, (11,)), (("qpos",), 0, (11,)), (("qvel",), 2, (11, 22)),
        (("actuator_force",), 3, (11, 22, 44)), (("actuator_force",), 3, (11, 22, 44)),
        (("actuator_force",), 5, (11, 22, 101)),
    ]


def test_fixed_frame_no_motion_inputs():
    items = build(loader.put_model(compile_model('<gyro site="fixed"/><accelerometer site="fixed"/>')))
    assert all("cvel" not in item.derivation.inputs for item in items)
    assert items[0].derivation.inputs == ()


def test_mixed_families_follow_forward_schedule():
    scene = compile_model('''<torque site="target"/><gyro site="target"/><contact data="found"/>
      <camprojection site="target" camera="eye"/><jointvel joint="hinge"/><clock/>
      <actuatorfrc actuator="drive"/><magnetometer site="target"/>''')
    model = loader.put_model(scene)
    steps = plan.forward_steps(plan.build_plan(model))
    assert [step.name for step in steps if step.group == "sensors"] == [
        "sensor_pos_scalar", "sensor_pos_frame", "sensor_contact", "sensor_vel_scalar",
        "sensor_vel_frame", "sensor_acc_scalar", "sensor_acc_frame",
    ]
    names = [step.name for step in steps]
    assert names.index("rne_postconstraint") < names.index("sensor_acc_frame")
    items = build(model)
    assert [item.sensor_id for item in items] == [5, 3, 7, 2, 4, 1, 1, 6, 0, 0, 0]
    assert set(items[1].derivation.inputs) == {"site_xpos", "cam_xpos", "cam_xmat"}
    assert items[2].derivation.inputs == ("site_xmat",)


def test_wrong_stage_is_not_silently_merged(scene):
    model = loader.put_model(scene)
    stages = model.sensor_needstage.copy()
    stages[0] = 2
    with pytest.raises(ValueError, match="invalid stage for FRAMEPOS"):
        build(replace(model, arrays={**model.arrays, "sensor_needstage": stages}))


def test_empty_and_disabled(scene):
    model = loader.put_model(scene)
    disabled = replace(model, opt=replace(model.opt, disableflags=model.opt.disableflags | DisableBit.SENSOR))
    assert build(disabled) == build(loader.put_model(compile_model(""))) == resolve([]) == ()


def test_unsupported_sensor():
    with pytest.raises(plan.UnsupportedPlanError, match="TOUCH"):
        build(loader.put_model(compile_model('<touch site="target"/>')))
