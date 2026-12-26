"""Scene.add_drone: the Drone handle, entity names, rotor constants in the model, hover and rotor commands."""

import math

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import NotBuiltError, SceneError

KF = 2.88e-8
SITES = ("rotor0", "rotor1", "rotor2", "rotor3")


def _actuators(model, prefix):
    """Ids of the rotor actuators of the drone whose entity prefix is ``prefix``, in site order."""
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + site) for site in SITES]
    assert all(a >= 0 for a in ids)
    return ids


def test_add_drone_returns_a_drone_handle():
    scene = ns.Scene()
    drone = scene.add_drone()
    assert isinstance(drone, ns.robotics.Drone)
    assert isinstance(drone.rotor, ns.robotics.RotorModel)
    assert drone.rotor == ns.robotics.RotorModel()
    assert drone.n_rotors == 4
    assert drone.entity.name == "drone"
    assert not drone.entity.bound
    with pytest.raises(NotBuiltError):
        drone.get_pos()
    sim = scene.build(nenv=2)
    assert drone.entity is scene.entity("drone")
    assert drone.entity is sim.entity("drone")
    assert "drone" in scene.entities()


def test_default_names_count_up():
    scene = ns.Scene()
    first = scene.add_drone(pos=(0.0, 0.0, 0.5))
    second = scene.add_drone(pos=(1.0, 0.0, 0.5))
    third = scene.add_drone(name="scout", pos=(-1.0, 0.0, 0.5))
    assert (first.entity.name, second.entity.name, third.entity.name) == ("drone", "drone_1", "scout")
    model = scene.build().mjmodel
    for prefix in ("drone/", "drone_1/", "scout/"):
        _actuators(model, prefix)
    assert model.nu == 12


def test_file_takes_every_source_add_robot_takes():
    text = ns.asset("drone").read_text()
    scene = ns.Scene()
    by_name = scene.add_drone(file="drone", pos=(0.0, 0.0, 0.5))
    scene.add_drone(file=text, name="from_text", pos=(1.0, 0.0, 0.5))
    assert by_name.entity.name == "drone"
    model = scene.build().mjmodel
    for prefix in ("drone/", "from_text/"):
        _actuators(model, prefix)
    with pytest.raises(SceneError):
        ns.Scene().add_drone(file="no_such_model")


def test_name_taken_and_after_build_are_refused():
    scene = ns.Scene()
    scene.add_plane(name="pad")
    with pytest.raises(SceneError):
        scene.add_drone(name="pad")
    scene.add_drone()
    scene.build()
    with pytest.raises(SceneError):
        scene.add_drone(name="late")


def test_missing_rotor_site_is_refused():
    rotor = ns.robotics.RotorModel(sites=("rotor0", "nowhere"), spin=(1, -1))
    with pytest.raises(SceneError, match="nowhere"):
        ns.Scene().add_drone(rotor=rotor)


def test_custom_rotor_model_sets_gear_and_control_range():
    rotor = ns.robotics.RotorModel(thrust_coefficient=3e-8, torque_coefficient=6e-10, max_speed=2000.0,
                                   spin=(-1, 1, -1, 1))
    scene = ns.Scene()
    drone = scene.add_drone(rotor=rotor)
    assert drone.rotor is rotor
    model = scene.build().mjmodel
    ids = _actuators(model, "drone/")
    expected = np.zeros((4, 6))
    expected[:, 2] = 1.0
    expected[:, 5] = [0.02, -0.02, 0.02, -0.02]           # -spin * km / kf
    np.testing.assert_allclose(model.actuator_gear[ids], expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(model.actuator_ctrlrange[ids], [[0.0, 3e-8 * 2000.0 ** 2]] * 4, rtol=1e-12)
    assert np.all(model.actuator_ctrllimited[ids] == 1)
    assert np.all(model.actuator_trntype[ids] == mujoco.mjtTrn.mjTRN_SITE)
    assert np.all(model.actuator_dyntype[ids] == mujoco.mjtDyn.mjDYN_NONE)


def test_default_rotor_model_matches_the_shipped_model():
    scene = ns.Scene()
    scene.add_drone()
    model = scene.build().mjmodel
    ids = _actuators(model, "drone/")
    np.testing.assert_allclose(model.actuator_ctrlrange[ids], [[0.0, KF * 2500.0 ** 2]] * 4, rtol=1e-12)
    assert model.body_mass.sum() == pytest.approx(0.027, rel=1e-9)


def test_motor_time_constant_sets_filterexact_dynamics():
    tau = 0.03
    scene = ns.Scene()
    scene.add_drone(rotor=ns.robotics.RotorModel(motor_time_constant=tau))
    sim = scene.build()
    model = sim.mjmodel
    ids = _actuators(model, "drone/")
    assert np.all(model.actuator_dyntype[ids] == mujoco.mjtDyn.mjDYN_FILTEREXACT)
    np.testing.assert_allclose(model.actuator_dynprm[ids, 0], tau, rtol=1e-12)
    assert model.na == 4
    assert sim.read("act")["act"].shape == (1, 4)


def test_get_pos_and_get_quat_delegate_to_the_entity():
    turn = (math.cos(0.3), 0.0, 0.0, math.sin(0.3))        # 0.6 rad about z
    scene = ns.Scene()
    drone = scene.add_drone(pos=(0.4, -0.2, 0.7), quat=turn)
    scene.build(nenv=3)
    entity = scene.entity("drone")
    np.testing.assert_array_equal(drone.get_pos(), entity.get_pos())
    np.testing.assert_array_equal(drone.get_quat(), entity.get_quat())
    np.testing.assert_allclose(drone.get_pos(), np.tile([0.4, -0.2, 0.7], (3, 1)), atol=1e-6)
    np.testing.assert_allclose(np.abs(np.sum(drone.get_quat() * np.asarray(turn), axis=1)), 1.0, atol=1e-6)
    assert drone.get_pos().shape == (3, 3)
    assert drone.get_quat().shape == (3, 4)


def test_set_rotor_speeds_with_env_ids_writes_only_those_rows():
    scene = ns.Scene()
    drone = scene.add_drone()
    sim = scene.build(nenv=3)
    columns = _actuators(sim.mjmodel, "drone/")           # one control per actuator, in actuator order
    speeds = np.array([[1000.0, 1100.0, 1200.0, 1300.0], [900.0, 800.0, 700.0, 600.0]])
    drone.set_rotor_speeds(speeds, env_ids=[0, 2])
    ctrl = sim.read("ctrl")["ctrl"]
    np.testing.assert_allclose(ctrl[[0, 2]][:, columns], KF * speeds ** 2, rtol=1e-5)
    np.testing.assert_array_equal(ctrl[1], 0.0)
    np.testing.assert_allclose(drone.get_rotor_speeds(env_ids=[0, 2]), speeds, rtol=1e-5)
    drone.set_rotor_speeds([1500.0] * 4, env_ids=[1])
    ctrl = sim.read("ctrl")["ctrl"]
    np.testing.assert_allclose(ctrl[1, columns], KF * 1500.0 ** 2, rtol=1e-5)
    np.testing.assert_allclose(ctrl[[0, 2]][:, columns], KF * speeds ** 2, rtol=1e-5)


def test_hover_over_a_plane_holds_altitude_cpu():
    scene = ns.Scene()
    scene.add_plane()
    drone = scene.add_drone(pos=(0.0, 0.0, 0.5))
    sim = scene.build(nenv=2, device="cpu")
    start = drone.get_pos().copy()
    np.testing.assert_allclose(start[:, 2], 0.5, atol=1e-6)
    hover = drone.hover_speed()
    assert hover == pytest.approx(math.sqrt(0.027 * 9.81 / (4 * KF)), rel=1e-3)
    drone.set_rotor_speeds([hover] * 4)
    steps = int(round(0.5 / sim.timestep))
    for _ in range(5):
        sim.step(steps // 5)
        assert np.all(np.abs(drone.get_pos()[:, 2] - 0.5) < 0.02)
    np.testing.assert_allclose(drone.get_pos()[:, :2], start[:, :2], atol=0.02)
    np.testing.assert_allclose(np.abs(drone.get_quat()[:, 0]), 1.0, atol=1e-3)


def test_drone_over_a_terrain_builds():
    # The rotor discs are cylinders without contact bits, so a terrain does not refuse the drone.
    scene = ns.Scene()
    scene.add_terrain("wave", size=(2.0, 2.0), difficulty=0.2)
    drone = scene.add_drone(pos=(0.0, 0.0, 1.0))
    sim = scene.build(device="cpu")
    assert sim.mjmodel.nhfield == 1
    assert drone.get_pos().shape == (1, 3)
