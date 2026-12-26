"""Lookups and reports on a Sim: element ids by name, sensor readings, joint columns, reset counts, the
last-run report and the warm-up."""

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.entity import JointInfo
from neuron_sim.errors import InvalidArgumentError, InvalidTypeError, OutOfRangeError, UnknownNameError
from neuron_sim.sim import Sim, element_id

IMU = """<mujoco model="imu">
  <compiler angle="radian"/>
  <option timestep="0.005"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="box" pos="0 0 1">
      <freejoint name="root"/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
      <site name="imu" pos="0.05 0 0"/>
    </body>
    <body name="pendulum" pos="1 0 1">
      <joint name="swing" type="hinge" axis="0 1 0" range="-1 1" limited="true"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.02" mass="0.3"/>
      <body name="bob" pos="0 0 -0.5">
        <joint name="wrist" type="ball"/>
        <geom size="0.05" mass="0.1"/>
      </body>
    </body>
  </worldbody>
  <sensor>
    <gyro name="gyro" site="imu"/>
    <accelerometer name="accel" site="imu"/>
  </sensor>
</mujoco>"""

WITH_USERDATA = """<mujoco model="userdata">
  <size nuserdata="2"/>
  <worldbody>
    <body name="ball" pos="0 0 1">
      <freejoint/>
      <geom size="0.1"/>
    </body>
  </worldbody>
</mujoco>"""

QVEL = np.array([0.1, -0.2, 0.3, 0.5, -1.0, 2.0, 0.7, 0.2, -0.4, 0.6])


def _sim(nenv=2, xml=IMU):
    return Sim(xml, nenv=nenv, device="cpu", dtype=np.float64)


def _scene_sim(*names):
    scene = ns.Scene()
    for name in names:
        scene.add_robot(IMU, name=name, pos=(0, 2 * len(scene.entities()), 0))
    return scene.build(nenv=2, dtype=np.float64)


# ------------------------------------------------------------------------------------------------ element_id

def test_element_id_finds_exact_names():
    sim = _sim()
    model = mujoco.MjModel.from_xml_string(IMU)
    for kind, name, obj in (("joint", "swing", mujoco.mjtObj.mjOBJ_JOINT),
                            ("body", "bob", mujoco.mjtObj.mjOBJ_BODY),
                            ("site", "imu", mujoco.mjtObj.mjOBJ_SITE),
                            ("sensor", "accel", mujoco.mjtObj.mjOBJ_SENSOR)):
        assert element_id(sim._model, kind, name) == mujoco.mj_name2id(model, obj, name), (kind, name)


def test_element_id_resolves_a_prefixed_short_name():
    sim = _scene_sim("drone")
    assert "drone/gyro" in sim.names("sensor")
    full = element_id(sim._model, "sensor", "drone/gyro")
    assert element_id(sim._model, "sensor", "gyro") == full
    assert element_id(sim._model, "joint", "wrist") == sim.names("joint").index("drone/wrist")


def test_element_id_refuses_an_ambiguous_short_name():
    sim = _scene_sim("left", "right")
    with pytest.raises(UnknownNameError, match="ambiguous") as raised:
        element_id(sim._model, "sensor", "gyro")
    assert "left/gyro" in str(raised.value) and "right/gyro" in str(raised.value)
    assert element_id(sim._model, "sensor", "right/gyro") == sim.names("sensor").index("right/gyro")


def test_element_id_reports_an_unknown_name():
    sim = _sim()
    with pytest.raises(UnknownNameError, match="did you mean 'gyro'"):
        element_id(sim._model, "sensor", "gyr")
    with pytest.raises(UnknownNameError):
        element_id(sim._model, "sensor", "")


def test_element_id_takes_an_integer_id():
    sim = _sim()
    assert element_id(sim._model, "sensor", 1) == 1
    assert element_id(sim._model, "joint", np.int64(2)) == 2
    with pytest.raises(OutOfRangeError):
        element_id(sim._model, "sensor", 2)
    with pytest.raises(OutOfRangeError):
        element_id(sim._model, "joint", -1)


@pytest.mark.parametrize("name", [True, np.bool_(False), 1.0, None, ("gyro",)])
def test_element_id_refuses_other_types(name):
    with pytest.raises(InvalidTypeError):
        element_id(_sim()._model, "sensor", name)


def test_element_id_refuses_an_unknown_kind():
    with pytest.raises(InvalidArgumentError):
        element_id(_sim()._model, "widget", "gyro")


# ------------------------------------------------------------------------------------------------ sensors

def _sensordata_slice(sim, name):
    model = sim.mjmodel
    sensor = model.sensor(name)
    start, size = int(sensor.adr[0]), int(sensor.dim[0])
    return sim.read("sensordata")["sensordata"][:, start:start + size]


def test_sensor_is_its_slice_of_sensordata():
    sim = _sim()
    sim.write(qvel=np.tile(QVEL, (2, 1)))
    sim.step(3)
    gyro, accel = sim.sensor("gyro"), sim.sensor("accel")
    assert gyro.shape == (2, 3) and accel.shape == (2, 3)
    assert gyro.dtype == sim.dtype
    np.testing.assert_array_equal(gyro, _sensordata_slice(sim, "gyro"))
    np.testing.assert_array_equal(accel, _sensordata_slice(sim, "accel"))
    np.testing.assert_array_equal(sim.sensor(0), gyro)
    np.testing.assert_array_equal(sim.sensor("accel", env_ids=[1]), accel[1:])


def test_sensor_matches_mujoco_after_forward():
    sim = _sim(nenv=1)
    sim.write(qvel=QVEL[None])
    sim.forward()
    model = mujoco.MjModel.from_xml_string(IMU)
    data = mujoco.MjData(model)
    data.qvel[:] = QVEL
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(sim.sensor("gyro")[0], data.sensor("gyro").data, atol=1e-9)
    np.testing.assert_allclose(sim.sensor("gyro")[0], QVEL[3:6], atol=1e-9)   # body frame; identity orientation


def test_sensor_returns_a_new_array():
    sim = _sim()
    sim.step(1)
    reading = sim.sensor("gyro")
    reading[:] = 123.0
    assert not np.any(sim.sensor("gyro") == 123.0)


def test_sensor_in_a_scene_takes_the_short_name():
    sim = _scene_sim("drone")
    sim.step(2)
    np.testing.assert_array_equal(sim.sensor("gyro"), sim.sensor("drone/gyro"))
    np.testing.assert_array_equal(sim.sensor("drone/accel"), _sensordata_slice(sim, "drone/accel"))


def test_sensor_errors():
    sim = _sim()
    with pytest.raises(UnknownNameError):
        sim.sensor("compass")
    with pytest.raises(OutOfRangeError):
        sim.sensor("gyro", env_ids=[2])
    with pytest.raises(InvalidTypeError):
        sim.sensor(1.5)


# ------------------------------------------------------------------------------------------------ joints

def test_joint_columns_of_free_hinge_and_ball_joints():
    sim = _sim()
    root, swing, wrist = sim.joint("root"), sim.joint("swing"), sim.joint("wrist")
    assert root == JointInfo(name="root", type="free", qpos=tuple(range(7)), dofs=tuple(range(6)), range=None,
                             qvel=tuple(range(6)))
    assert swing == JointInfo(name="swing", type="hinge", qpos=(7,), dofs=(6,), range=(-1.0, 1.0), qvel=(6,))
    assert wrist == JointInfo(name="wrist", type="ball", qpos=(8, 9, 10, 11), dofs=(7, 8, 9), range=None,
                              qvel=(7, 8, 9))
    assert sim.joint(1) == swing


def test_joint_columns_address_the_state():
    sim = _sim()
    sim.write(qvel=np.tile(QVEL, (2, 1)))
    qvel = sim.read("qvel")["qvel"]
    np.testing.assert_array_equal(qvel[:, list(sim.joint("wrist").qvel)], np.tile(QVEL[7:10], (2, 1)))
    qpos = sim.read("qpos")["qpos"]
    np.testing.assert_array_equal(qpos[:, list(sim.joint("root").qpos)][:, :3], np.tile([0.0, 0.0, 1.0], (2, 1)))


def test_joint_in_a_scene_has_the_full_name():
    sim = _scene_sim("drone")
    info = sim.joint("swing")
    assert info.name == "drone/swing"
    assert info == sim.joint("drone/swing")
    entity = sim.entity("drone")
    assert entity.joint("swing").qpos == info.qpos and entity.joint("swing").qvel == info.qvel


def test_joint_errors():
    sim = _sim()
    with pytest.raises(UnknownNameError, match="did you mean 'swing'"):
        sim.joint("swng")
    with pytest.raises(OutOfRangeError):
        sim.joint(3)
    with pytest.raises(InvalidTypeError):
        sim.joint(True)


# ------------------------------------------------------------------------------------------------ reset counts

def test_reset_counts_start_at_one_and_count_each_reset():
    sim = _sim(nenv=3)
    counts = sim.reset_counts()
    assert counts.dtype == np.uint32 and counts.shape == (3,)
    np.testing.assert_array_equal(counts, [1, 1, 1])
    sim.reset([1])
    np.testing.assert_array_equal(sim.reset_counts(), [1, 2, 1])
    sim.reset([1, 1])                                  # a row given twice counts once
    np.testing.assert_array_equal(sim.reset_counts(), [1, 3, 1])
    sim.reset()
    np.testing.assert_array_equal(sim.reset_counts(), [2, 4, 2])
    np.testing.assert_array_equal(sim.reset_counts([2, 1]), [2, 4])


def test_reset_counts_are_what_a_policy_sees():
    sim = _sim(nenv=2)
    sim.reset([0])
    seen = []

    def policy(sim, env_ids, start, episodes):
        seen.append(episodes.copy())
        return {}

    before = sim.reset_counts()
    sim.reset(policy=policy)
    np.testing.assert_array_equal(seen[0], before)
    np.testing.assert_array_equal(sim.reset_counts(), before + 1)


def test_reset_counts_returns_a_copy_and_checks_env_ids():
    sim = _sim()
    counts = sim.reset_counts()
    counts[:] = 99
    np.testing.assert_array_equal(sim.reset_counts(), [1, 1])
    with pytest.raises(OutOfRangeError):
        sim.reset_counts([5])
    with pytest.raises(InvalidTypeError):
        sim.reset_counts([[0]])


# ------------------------------------------------------------------------------------------------ last run

def test_last_run_is_none_before_stepping():
    assert _sim().last_run() is None


def test_last_run_after_a_step():
    sim = _sim()
    sim.step(2)
    report = sim.last_run()
    assert report["device"] == "cpu"
    assert report["settings_ignored"] is None
    assert report["nstep"] == 2
    assert report["execution"] == "reference"
    assert report["steps"] and all(step["device"] == "cpu" for step in report["steps"])


def test_last_run_after_a_forward_and_a_new_copy_each_time():
    sim = _sim()
    sim.forward()
    report = sim.last_run()
    assert report["nstep"] == 0 and report["device"] == "cpu"
    report["device"] = "elsewhere"
    report["steps"].clear()
    again = sim.last_run()
    assert again["device"] == "cpu" and again["steps"]


def test_last_run_is_per_sim():
    first, second = _sim(), _sim()
    first.step(1)
    assert second.last_run() is None
    second.forward()
    assert first.last_run()["nstep"] == 1 and second.last_run()["nstep"] == 0


def test_last_run_counts_the_whole_call_when_terms_run_between_steps(monkeypatch):
    from neuron_sim.runtime import attach

    sim = _sim()
    calls = []
    monkeypatch.setattr(attach, "call", lambda sim, topic, name, stage, constants: calls.append(name))
    # A real stage row: Sim.step also reads its reads and writes (to say which terms wrote when one fails).
    sim._terms = (("test", "between", attach.Stage(mode="after"), None),)
    sim.step(3)
    assert calls == ["between"] * 3
    report = sim.last_run()
    assert report["nstep"] == 3                        # the whole call, though the steps ran one at a time
    assert report["steps"] and report["device"] == "cpu"


def test_terms_run_each_step_without_substeps(monkeypatch):
    from neuron_sim.runtime import attach, plan

    sim = _sim()
    seen = []
    monkeypatch.setattr(attach, "call", lambda sim, topic, name, stage, constants: None)
    monkeypatch.setattr(sim, "_run_plan", lambda count: seen.append((count, plan.SUBSTEPS.get())))
    sim._terms = (("test", "between", attach.Stage(mode="before"), None),)
    with ns.substeps(4):
        sim.step(2)
        assert plan.SUBSTEPS.get() == (4, False)      # the setting is back for the rest of the block
    assert seen == [(1, (1, False))] * 2                # each single step ran without grouping


# ------------------------------------------------------------------------------------------------ warm-up

def test_warmup_runs_and_leaves_the_state_as_it_was():
    sim, plain = _sim(), _sim()
    sim.write(qvel=np.tile(QVEL, (2, 1)))
    plain.write(qvel=np.tile(QVEL, (2, 1)))
    before = sim.read("qpos", "qvel", "time")
    counts = sim.reset_counts()
    assert sim.warmup() is True
    after = sim.read("qpos", "qvel", "time")
    for name in before:
        np.testing.assert_array_equal(after[name], before[name], err_msg=name)
    np.testing.assert_array_equal(sim.reset_counts(), counts)
    assert sim.last_run()["nstep"] == 1                # the warm-up step
    sim.step(10)
    plain.step(10)
    np.testing.assert_array_equal(sim.read("qpos")["qpos"], plain.read("qpos")["qpos"])


def test_warmup_is_skipped_with_a_warning_for_userdata():
    sim = _sim(xml=WITH_USERDATA)
    with pytest.warns(UserWarning, match="skipped the warm-up") as caught:
        assert sim.warmup() is False
    skipped = [item for item in caught if "skipped the warm-up" in str(item.message)]
    assert skipped[0].filename == __file__             # the warning points at the warmup call
    np.testing.assert_array_equal(sim.read("time")["time"], 0)
    assert sim.last_run() is None
