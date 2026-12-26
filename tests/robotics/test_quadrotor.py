"""Quadrotor drones: the rotor law, the drone model specification, the shipped model and the Drone handle."""

import math
import os

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.entity import Entity
from neuron_sim.errors import (ControlError, InvalidArgumentError, InvalidTypeError, NotBuiltError, SceneError,
                               ShapeError)
from neuron_sim.robotics.quadrotor import Drone, RotorModel, drone_spec

KF = 2.88e-8
KM = 7.24e-10
SITES = ("rotor0", "rotor1", "rotor2", "rotor3")
SPIN = (1, -1, 1, -1)
MASS = 0.027

# A user drone with its own rotor site names, a site actuator to be replaced and a mesh in a sub-folder.
USER_DRONE = """<mujoco model="user_drone">
  <compiler meshdir="parts"/>
  <asset><mesh name="shell" file="shell.obj"/></asset>
  <worldbody>
    <body name="frame">
      <freejoint/>
      <geom type="box" size="0.05 0.05 0.01" mass="0.1"/>
      <geom type="mesh" mesh="shell" mass="0.01" contype="0" conaffinity="0"/>
      <site name="m0" pos="0.08 0 0"/>
      <site name="m1" pos="-0.08 0 0"/>
      <site name="probe" pos="0 0 0"/>
    </body>
  </worldbody>
  <actuator>
    <general name="old" site="m0" gear="0 0 2 0 0 0" ctrlrange="0 1"/>
  </actuator>
</mujoco>
"""

SHELL_OBJ = """v -0.02 -0.02 0
v 0.02 -0.02 0
v 0 0.02 0
v 0 0 0.02
f 1 3 2
f 1 2 4
f 2 3 4
f 3 1 4
"""


def _names(model, kind, count):
    return [mujoco.mj_id2name(model, kind, i) for i in range(count)]


def _site_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)


def _yaw(quat):
    """Yaw angle (rotation about world z) of unit quaternions ``(w, x, y, z)``, ``(n, 4)``."""
    w, x, y, z = (np.asarray(quat, dtype=np.float64)[:, k] for k in range(4))
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _drone(nenv=1, source=None, rotor=None):
    sim = ns.Sim(source if source is not None else ns.asset("drone"), nenv=nenv, device="cpu")
    return sim, Drone(sim.entity("base"), rotor)


@pytest.fixture
def user_file(tmp_path):
    folder = tmp_path / "user"
    (folder / "parts").mkdir(parents=True)
    (folder / "parts" / "shell.obj").write_text(SHELL_OBJ)
    path = folder / "user_drone.xml"
    path.write_text(USER_DRONE)
    return path


# ------------------------------------------------------------------ RotorModel


def test_rotor_model_defaults():
    rotor = RotorModel()
    assert rotor.thrust_coefficient == KF
    assert rotor.torque_coefficient == KM
    assert rotor.max_speed == 2500.0
    assert rotor.sites == SITES
    assert rotor.spin == SPIN
    assert rotor.motor_time_constant is None
    assert rotor.n_rotors == 4
    assert rotor.max_thrust == pytest.approx(KF * 2500.0 ** 2)
    assert rotor.max_thrust == pytest.approx(0.18)


def test_thrust_is_quadratic_and_clipped():
    rotor = RotorModel()
    speed = np.array([[0.0, 500.0, 1000.0, 2000.0], [-10.0, 2500.0, 3000.0, 1e9]])
    thrust = rotor.thrust(speed)
    assert thrust.shape == speed.shape
    assert thrust.dtype == np.float64
    np.testing.assert_allclose(thrust[0], KF * speed[0] ** 2, rtol=1e-12)
    np.testing.assert_allclose(thrust[1], [0.0, rotor.max_thrust, rotor.max_thrust, rotor.max_thrust],
                               rtol=1e-12)
    assert rotor.thrust(1000.0) == pytest.approx(KF * 1e6)


def test_torque_sign_follows_spin():
    rotor = RotorModel()
    speed = np.full(4, 1500.0)
    torque = rotor.torque(speed)
    np.testing.assert_allclose(torque, -np.asarray(SPIN) * KM * 1500.0 ** 2, rtol=1e-12)
    assert torque[0] < 0 < torque[1]
    assert torque.sum() == pytest.approx(0.0, abs=1e-18)
    batch = rotor.torque(np.full((3, 4), 2000.0))
    assert batch.shape == (3, 4)
    np.testing.assert_allclose(rotor.torque(1500.0), torque, rtol=1e-12)
    np.testing.assert_allclose(rotor.torque([-5.0, 0.0, 9000.0, 0.0]),
                               [0.0, 0.0, -KM * 2500.0 ** 2, 0.0], rtol=1e-12, atol=0)


def test_torque_needs_one_speed_per_rotor():
    rotor = RotorModel()
    for shape in ((3,), (1,), (4, 1), (2, 3)):
        with pytest.raises(ShapeError):
            rotor.torque(np.ones(shape))


def test_speed_for_thrust_inverts_thrust():
    rotor = RotorModel(thrust_coefficient=3e-8, max_speed=2000.0)
    speed = np.array([0.0, 100.0, 1234.5, 2000.0])
    np.testing.assert_allclose(rotor.speed_for_thrust(rotor.thrust(speed)), speed, rtol=1e-12)
    np.testing.assert_allclose(rotor.speed_for_thrust([-1.0, 10.0]), [0.0, 2000.0], rtol=1e-12)


@pytest.mark.parametrize("method", ["thrust", "torque", "speed_for_thrust"])
def test_rotor_math_refuses_non_finite_values(method):
    with pytest.raises(InvalidArgumentError):
        getattr(RotorModel(), method)([1.0, np.nan, 1.0, 1.0])


def test_rotor_model_normalises_sequences():
    rotor = RotorModel(sites=["a", "b"], spin=[1.0, -1], max_speed=np.float32(100))
    assert rotor.sites == ("a", "b")
    assert rotor.spin == (1, -1)
    assert all(type(value) is int for value in rotor.spin)
    assert isinstance(rotor.max_speed, float)
    assert hash(rotor) == hash(RotorModel(sites=("a", "b"), spin=(1, -1), max_speed=100.0))
    assert RotorModel(sites="solo", spin=(1,)).sites == ("solo",)


@pytest.mark.parametrize("arguments", [
    {"thrust_coefficient": 0.0},
    {"thrust_coefficient": -1e-8},
    {"thrust_coefficient": math.nan},
    {"torque_coefficient": 0.0},
    {"torque_coefficient": math.inf},
    {"max_speed": 0.0},
    {"max_speed": -1.0},
    {"spin": (1, -1, 1)},
    {"spin": (1, 0, 1, -1)},
    {"spin": (1, -1, 2, -1)},
    {"spin": (True, -1, 1, -1)},
    {"sites": ("rotor0", "rotor0", "rotor2", "rotor3")},
    {"sites": ("rotor0", "", "rotor2", "rotor3")},
    {"sites": (), "spin": ()},
    {"motor_time_constant": 0.0},
    {"motor_time_constant": -0.01},
    {"motor_time_constant": math.inf},
])
def test_rotor_model_refuses_bad_values(arguments):
    with pytest.raises(InvalidArgumentError):
        RotorModel(**arguments)


@pytest.mark.parametrize("arguments", [
    {"thrust_coefficient": "fast"},
    {"max_speed": True},
    {"torque_coefficient": None},
    {"spin": 1},
    {"sites": 5},
])
def test_rotor_model_refuses_bad_types(arguments):
    with pytest.raises(InvalidTypeError):
        RotorModel(**arguments)


def test_rotor_model_is_frozen():
    rotor = RotorModel()
    with pytest.raises(AttributeError):
        rotor.max_speed = 10.0


# ------------------------------------------------------------------ the shipped model


def test_drone_asset_is_shipped_and_loads():
    assert "drone" in ns.assets.names()
    path = ns.asset("drone")
    assert os.fspath(path).endswith(os.path.join("drone", "quadrotor.xml"))
    model = mujoco.MjModel.from_xml_path(os.fspath(path))
    assert model.nbody == 2
    assert model.njnt == 1 and model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, 0) == "root"
    assert model.body_mass.sum() == pytest.approx(MASS, rel=1e-9)
    assert model.nu == 4
    assert _names(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 4) == list(SITES)
    assert np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_SITE)
    assert [int(model.actuator_trnid[a, 0]) for a in range(4)] == [_site_id(model, s) for s in SITES]
    np.testing.assert_allclose(model.actuator_gear[:, 2], 1.0)
    np.testing.assert_allclose(model.actuator_gear[:, 5], -np.asarray(SPIN) * KM / KF, rtol=1e-3)
    np.testing.assert_allclose(model.actuator_ctrlrange, [[0.0, 0.18]] * 4)
    assert np.all(model.actuator_ctrllimited == 1)
    assert _site_id(model, "imu") >= 0
    assert model.nsensor == 3
    sensor_types = sorted(int(t) for t in model.sensor_type)
    assert sensor_types == sorted(int(t) for t in (mujoco.mjtSensor.mjSENS_GYRO, mujoco.mjtSensor.mjSENS_ACCELEROMETER,
                                                   mujoco.mjtSensor.mjSENS_FRAMEQUAT))
    discs = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER]
    assert len(discs) == 4
    assert all(model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0 for g in discs)
    assert all(model.geom_group[g] == 1 for g in discs)


def test_drone_asset_rotor_sites_are_in_x_configuration():
    model = mujoco.MjModel.from_xml_path(os.fspath(ns.asset("drone")))
    positions = np.array([model.site_pos[_site_id(model, s)] for s in SITES])
    np.testing.assert_allclose(positions, [[0.045, -0.045, 0.006], [-0.045, -0.045, 0.006],
                                           [-0.045, 0.045, 0.006], [0.045, 0.045, 0.006]])
    # Diagonal rotors spin the same way, so equal speeds give no roll, pitch or yaw torque.
    np.testing.assert_allclose(positions[0, :2] + positions[2, :2], 0.0, atol=1e-12)
    np.testing.assert_allclose(positions[1, :2] + positions[3, :2], 0.0, atol=1e-12)


# ------------------------------------------------------------------ drone_spec


def test_drone_spec_default_matches_rotor_model():
    rotor = RotorModel()
    model = drone_spec().compile()
    assert model.nu == 4
    assert _names(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 4) == list(SITES)
    assert np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_SITE)
    assert [int(model.actuator_trnid[a, 0]) for a in range(4)] == [_site_id(model, s) for s in SITES]
    expected_gear = np.zeros((4, 6))
    expected_gear[:, 2] = 1.0
    expected_gear[:, 5] = -np.asarray(SPIN) * KM / KF
    np.testing.assert_allclose(model.actuator_gear, expected_gear, rtol=1e-12, atol=0)
    np.testing.assert_allclose(model.actuator_ctrlrange, [[0.0, rotor.max_thrust]] * 4, rtol=1e-12)
    assert np.all(model.actuator_ctrllimited == 1)
    assert np.all(model.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED)
    np.testing.assert_allclose(model.actuator_gainprm[:, 0], 1.0)
    np.testing.assert_allclose(model.actuator_gainprm[:, 1:], 0.0)
    assert np.all(model.actuator_biastype == mujoco.mjtBias.mjBIAS_NONE)
    np.testing.assert_allclose(model.actuator_biasprm, 0.0)
    assert np.all(model.actuator_dyntype == mujoco.mjtDyn.mjDYN_NONE)
    assert model.na == 0
    assert model.body_mass.sum() == pytest.approx(MASS, rel=1e-9)


def test_drone_spec_custom_rotor_changes_gear_range_and_dynamics():
    rotor = RotorModel(thrust_coefficient=3e-8, torque_coefficient=6e-10, max_speed=2000.0, spin=(-1, 1, -1, 1),
                       motor_time_constant=0.02)
    model = drone_spec(rotor).compile()
    np.testing.assert_allclose(model.actuator_gear[:, 5], [0.02, -0.02, 0.02, -0.02], rtol=1e-12)
    np.testing.assert_allclose(model.actuator_ctrlrange[:, 1], 3e-8 * 2000.0 ** 2, rtol=1e-12)
    assert np.all(model.actuator_dyntype == mujoco.mjtDyn.mjDYN_FILTEREXACT)
    np.testing.assert_allclose(model.actuator_dynprm[:, 0], 0.02, rtol=1e-12)
    assert model.na == 4


def test_drone_spec_returns_a_new_spec_each_call():
    first, second = drone_spec(), drone_spec()
    assert first is not second
    first.compile()
    assert second.compile().nu == 4


def test_drone_spec_refuses_a_missing_rotor_site():
    with pytest.raises(SceneError, match="nowhere"):
        drone_spec(RotorModel(sites=("rotor0", "nowhere"), spin=(1, -1)))


def test_drone_spec_refuses_bad_arguments(tmp_path):
    with pytest.raises(InvalidTypeError):
        drone_spec({"thrust_coefficient": 1e-8})
    with pytest.raises(InvalidTypeError):
        drone_spec(file=42)
    with pytest.raises(SceneError):
        drone_spec(file=tmp_path / "missing.xml")
    broken = tmp_path / "broken.xml"
    broken.write_text("<mujoco><worldbody><body></mujoco>")
    with pytest.raises(SceneError):
        drone_spec(file=broken)


def test_drone_spec_user_file_replaces_site_actuators_and_makes_assets_absolute(user_file, tmp_path,
                                                                                monkeypatch):
    rotor = RotorModel(sites=("m0", "m1"), spin=(1, -1), motor_time_constant=0.05)
    spec = drone_spec(rotor, file=user_file)
    mesh_file = spec.meshes[0].file
    assert os.path.isabs(mesh_file)
    assert os.path.normpath(mesh_file) == os.path.normpath(user_file.parent / "parts" / "shell.obj")
    monkeypatch.chdir(tmp_path)
    model = spec.compile()
    assert _names(model, mujoco.mjtObj.mjOBJ_ACTUATOR, model.nu) == ["m0", "m1"]
    assert [int(model.actuator_trnid[a, 0]) for a in range(2)] == [_site_id(model, "m0"), _site_id(model, "m1")]
    np.testing.assert_allclose(model.actuator_gear[:, 2], 1.0)
    np.testing.assert_allclose(model.actuator_gear[:, 5], [-KM / KF, KM / KF], rtol=1e-12)
    np.testing.assert_allclose(model.actuator_dynprm[:, 0], 0.05)


def test_drone_spec_points_sensors_of_replaced_actuators_at_the_rotor_actuators(user_file):
    path = user_file.parent / "with_sensor.xml"          # next to user_file, so its mesh folder is found
    path.write_text(USER_DRONE.replace(
        "</actuator>", '</actuator>\n  <sensor><actuatorfrc name="thrust0" actuator="old"/></sensor>'))
    model = drone_spec(RotorModel(sites=("m0", "m1"), spin=(1, -1)), file=path).compile()
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "thrust0")
    assert model.sensor_objtype[index] == mujoco.mjtObj.mjOBJ_ACTUATOR
    assert model.sensor_objid[index] == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "m0")


def test_drone_spec_accepts_a_spec_and_copies_it():
    source = mujoco.MjSpec.from_file(os.fspath(ns.asset("drone")))
    spec = drone_spec(RotorModel(max_speed=1000.0), file=source)
    assert spec is not source
    assert source.compile().actuator_ctrlrange[0, 1] == pytest.approx(0.18)
    assert spec.compile().actuator_ctrlrange[0, 1] == pytest.approx(KF * 1000.0 ** 2)


def test_drone_spec_takes_a_shipped_name_and_mjcf_text():
    by_name = drone_spec(file="drone").compile()
    by_text = drone_spec(file=ns.asset("drone").read_text()).compile()
    default = drone_spec().compile()
    for model in (by_name, by_text):
        assert _names(model, mujoco.mjtObj.mjOBJ_ACTUATOR, model.nu) == list(SITES)
        np.testing.assert_allclose(model.actuator_gear, default.actuator_gear)
        np.testing.assert_allclose(model.actuator_ctrlrange, default.actuator_ctrlrange)


def test_drone_spec_refuses_a_name_clash(tmp_path):
    clash = USER_DRONE.replace('<general name="old" site="m0"', '<general name="m1" site="probe"')
    clash = clash.replace('<compiler meshdir="parts"/>', "").replace(
        '<asset><mesh name="shell" file="shell.obj"/></asset>', "").replace(
        '<geom type="mesh" mesh="shell" mass="0.01" contype="0" conaffinity="0"/>', "")
    path = tmp_path / "clash.xml"
    path.write_text(clash)
    with pytest.raises(SceneError, match="m1"):
        drone_spec(RotorModel(sites=("m0", "m1"), spin=(1, -1)), file=path)


# ------------------------------------------------------------------ the Drone handle


def test_hover_speed_carries_the_weight():
    sim, drone = _drone()
    mjm = mujoco.MjModel.from_xml_path(os.fspath(ns.asset("drone")))
    gravity = float(np.linalg.norm(mjm.opt.gravity))
    expected = math.sqrt(float(mjm.body_mass.sum()) * gravity / (4 * KF))
    assert drone.hover_speed() == pytest.approx(expected, rel=1e-5)
    assert drone.hover_speed() == pytest.approx(math.sqrt(MASS * 9.81 / (4 * KF)), rel=1e-5)
    assert drone.rotor.thrust(drone.hover_speed()) * 4 == pytest.approx(MASS * gravity, rel=1e-5)


def test_hover_speed_follows_a_drawn_mass():
    """With every row drawn at twice the model mass, the hover speed is sqrt(2) times the model one."""
    _, plain = _drone(nenv=2)
    sim = ns.Sim(ns.asset("drone"), nenv=2, device="cpu", options=[ns.randomize.Options(mass=(2.0, 2.0))])
    drone = Drone(sim.entity("base"))
    assert isinstance(drone.hover_speed(), float)
    assert drone.hover_speed() == pytest.approx(math.sqrt(2.0) * plain.hover_speed(), rel=1e-6)
    np.testing.assert_allclose(drone.hover_speed(env_ids=[1, 0]), math.sqrt(2.0) * plain.hover_speed(), rtol=1e-6)


def test_hover_speed_per_environment_with_drawn_masses():
    """Drawn masses that differ between rows give one hover speed per row; without env_ids it is refused."""
    sim = ns.Sim(ns.asset("drone"), nenv=4, device="cpu", options=[ns.randomize.Options(mass=(0.8, 1.2), seed=3)])
    drone = Drone(sim.entity("base"))
    with pytest.raises(InvalidArgumentError, match="env_ids"):
        drone.hover_speed()
    records = sim.solver("randomize").read("body_mass")["body_mass"].astype(np.float64)
    gravity = float(np.linalg.norm(sim._model.opt.gravity))
    expected = np.sqrt(records[:, drone._entity._bodies].sum(axis=1) * gravity / (4 * KF))
    ids = np.arange(4)
    hover = drone.hover_speed(env_ids=ids)
    assert hover.shape == (4,) and hover.dtype == np.float64
    np.testing.assert_allclose(hover, expected, rtol=1e-6)
    np.testing.assert_allclose(drone.hover_speed(env_ids=[2]), expected[[2]], rtol=1e-6)

    # Each row then holds its altitude at its own hover speed.
    start = drone.get_pos().copy()
    drone.set_rotor_speeds(np.repeat(hover[:, None], drone.n_rotors, axis=1), env_ids=ids)
    sim.step(int(round(0.5 / sim.timestep)))
    assert np.all(np.abs(drone.get_pos()[:, 2] - start[:, 2]) < 0.02)


def test_hover_speed_without_environments_uses_the_model_mass():
    """With body records declared and no environment, hover_speed() is the model-mass speed, not an IndexError."""
    _, plain = _drone()
    sim = ns.Sim(ns.asset("drone"), nenv=0, device="cpu", options=[ns.randomize.Options(mass=(0.8, 1.2))])
    drone = Drone(sim.entity("base"))
    hover = drone.hover_speed()
    assert isinstance(hover, float)
    assert hover == pytest.approx(plain.hover_speed(), rel=1e-6)


def test_hover_speed_with_env_ids_and_model_masses():
    sim, drone = _drone(nenv=3)
    hover = drone.hover_speed(env_ids=[0, 2])
    assert hover.shape == (2,)
    np.testing.assert_array_equal(hover, drone.hover_speed())


def test_rotor_commands_write_the_rotor_controls():
    sim, drone = _drone(nenv=3)
    assert drone.n_rotors == 4
    speeds = np.array([[1000.0, 1100.0, 1200.0, 1300.0], [900.0, 800.0, 700.0, 600.0]])
    drone.set_rotor_speeds(speeds, env_ids=[0, 2])
    ctrl = sim.read("ctrl")["ctrl"]
    np.testing.assert_allclose(ctrl[[0, 2]], KF * speeds ** 2, rtol=1e-5)
    np.testing.assert_array_equal(ctrl[1], 0.0)
    np.testing.assert_allclose(drone.get_rotor_speeds(env_ids=[0, 2]), speeds, rtol=1e-5)
    assert drone.get_rotor_speeds().shape == (3, 4)
    assert drone.get_rotor_speeds().dtype == np.float64

    drone.set_rotor_speeds([1500.0] * 4)
    np.testing.assert_allclose(sim.read("ctrl")["ctrl"], KF * 1500.0 ** 2, rtol=1e-5)
    drone.set_rotor_speeds([5000.0, -10.0, 1.0, 0.0], env_ids=[1])
    np.testing.assert_allclose(sim.read("ctrl", env_ids=[1])["ctrl"][0], [0.18, 0.0, KF, 0.0], rtol=1e-5)


def test_set_thrusts_clips_to_the_rotor_range():
    sim, drone = _drone(nenv=2)
    drone.set_thrusts([[0.05, 0.06, 0.07, 0.08], [1.0, -1.0, 0.0, 0.18]])
    np.testing.assert_allclose(sim.read("ctrl")["ctrl"], [[0.05, 0.06, 0.07, 0.08], [0.18, 0.0, 0.0, 0.18]],
                               rtol=1e-6)
    np.testing.assert_allclose(drone.get_rotor_speeds()[0], np.sqrt(np.array([0.05, 0.06, 0.07, 0.08]) / KF),
                               rtol=1e-5)


def test_rotor_commands_refuse_bad_values():
    sim, drone = _drone(nenv=2)
    with pytest.raises(ShapeError):
        drone.set_rotor_speeds([1000.0] * 3)
    with pytest.raises(ShapeError):
        drone.set_thrusts(np.zeros((3, 4)))
    with pytest.raises(InvalidArgumentError):
        drone.set_rotor_speeds([1000.0, np.inf, 1000.0, 1000.0])
    with pytest.raises(InvalidArgumentError):
        drone.set_thrusts([0.1, np.nan, 0.1, 0.1])
    np.testing.assert_array_equal(sim.read("ctrl")["ctrl"], 0.0)


def test_rotor_wrench_is_host_arithmetic():
    _, drone = _drone()
    speed = np.array([[1000.0, 1200.0, 1400.0, 1600.0]])
    thrust, torque = drone.rotor_wrench(speed)
    np.testing.assert_allclose(thrust, KF * speed ** 2, rtol=1e-12)
    np.testing.assert_allclose(torque, -np.asarray(SPIN) * KM * speed ** 2, rtol=1e-12)
    thrust, torque = drone.rotor_wrench(1000.0)
    assert thrust.shape == torque.shape == (4,)


def test_drone_delegates_to_the_entity():
    sim, drone = _drone(nenv=2)
    entity = sim.entity("base")
    assert drone.entity is entity
    assert drone.name == "base"
    assert drone.is_free
    np.testing.assert_array_equal(drone.get_pos(), entity.get_pos())
    np.testing.assert_array_equal(drone.get_quat(), entity.get_quat())
    drone.set_pos([0.0, 0.0, 2.0], env_ids=[1])
    np.testing.assert_allclose(entity.get_pos()[1], [0.0, 0.0, 2.0])
    assert "get_vel" in dir(drone)
    with pytest.raises(AttributeError):
        _ = drone._bodies
    with pytest.raises(AttributeError):
        _ = drone.no_such_attribute
    assert repr(drone).startswith("Drone('base', rotors=4")


def test_drone_refuses_bad_arguments():
    with pytest.raises(InvalidTypeError):
        Drone("base")
    sim = ns.Sim(ns.asset("drone"), device="cpu")
    with pytest.raises(InvalidTypeError):
        Drone(sim.entity("base"), rotor="fast")


def test_unbound_drone_raises_not_built():
    drone = Drone(Entity("drone"))
    assert "not built" in repr(drone)
    with pytest.raises(NotBuiltError):
        drone.hover_speed()
    with pytest.raises(NotBuiltError):
        drone.set_rotor_speeds([1000.0] * 4)
    with pytest.raises(NotBuiltError):
        drone.get_pos()


def test_missing_rotor_actuator_is_a_control_error():
    sim = ns.Sim(ns.asset("drone"), device="cpu")
    drone = Drone(sim.entity("base"), RotorModel(sites=("rotor0", "imu"), spin=(1, -1)))
    with pytest.raises(ControlError, match="imu"):
        drone.set_thrusts([0.1, 0.1])
    np.testing.assert_array_equal(sim.read("ctrl")["ctrl"], 0.0)


# ------------------------------------------------------------------ flight on cpu


@pytest.mark.parametrize("source", ["asset", "spec"])
def test_equal_rotors_at_hover_speed_hold_altitude(source):
    rotor = RotorModel()
    sim, drone = _drone(nenv=2, source=drone_spec(rotor) if source == "spec" else None, rotor=rotor)
    start = drone.get_pos().copy()
    drone.set_rotor_speeds([drone.hover_speed()] * 4)
    steps = int(round(0.5 / sim.timestep))
    for _ in range(5):
        sim.step(steps // 5)
        assert np.all(np.abs(drone.get_pos()[:, 2] - start[:, 2]) < 0.02)
    np.testing.assert_allclose(drone.get_pos()[:, :2], start[:, :2], atol=0.02)
    np.testing.assert_allclose(np.abs(drone.get_quat()[:, 0]), 1.0, atol=1e-3)


def test_without_thrust_the_drone_falls():
    sim, drone = _drone()
    sim.step(int(round(0.5 / sim.timestep)))
    assert drone.get_pos()[0, 2] < -1.0


@pytest.mark.parametrize("faster", [+1, -1])
def test_unequal_spin_pairs_yaw_the_body(faster):
    sim, drone = _drone(nenv=2)
    hover = drone.hover_speed()
    high = 1.05 * hover
    low = math.sqrt(2.0 * hover ** 2 - high ** 2)          # same total thrust as hover
    speeds = np.array([high if spin == faster else low for spin in SPIN])
    torque = drone.rotor_wrench(speeds)[1].sum()
    expected = -faster                                     # spin +1 rotors twist the body to -z
    assert np.sign(torque) == expected
    drone.set_rotor_speeds(speeds)
    sim.step(int(round(0.1 / sim.timestep)))
    assert np.all(np.sign(drone.get_ang()[:, 2]) == expected)
    assert np.all(np.sign(_yaw(drone.get_quat())) == expected)
    assert np.all(np.abs(drone.get_ang()[:, :2]) < 1e-2 * np.abs(drone.get_ang()[:, 2:]))
    assert np.all(np.abs(drone.get_pos()[:, 2]) < 0.02)


def test_motor_time_constant_lags_the_thrust():
    tau = 0.05
    rotor = RotorModel(motor_time_constant=tau)
    sim, drone = _drone(source=drone_spec(rotor), rotor=rotor)
    drone.set_thrusts([0.1] * 4)
    sim.step(1)
    act = sim.read("act")["act"][0]
    expected = 0.1 * (1.0 - math.exp(-sim.timestep / tau))
    np.testing.assert_allclose(act, expected, rtol=1e-3)
    sim.step(int(round(5 * tau / sim.timestep)))
    assert np.all(sim.read("act")["act"][0] > 0.95 * 0.1)
