"""Scene.build failures: handles go back to unbound, keyframes stay when they were not the cause, custom
tuples follow replaced actuators and kept world elements, and bad nenv or dt are refused up front."""

import warnings

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import InvalidArgumentError, InvalidTypeError, NotBuiltError, SceneError

WITH_KEYFRAME = """<mujoco model="stand">
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.05"/>
    <body name="crate" pos="0 0 0.5">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
  <keyframe><key name="high" qpos="0 0 2 1 0 0 0"/></keyframe>
</mujoco>"""

# One hinge with one motor; the tuple names the motor and a world site.
ARM = """<mujoco model="arm">
  <worldbody>
    <site name="marker" pos="1 0 0"/>
    <body name="upper" pos="0 0 1">
      <joint name="shoulder" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.05" fromto="0 0 0 0.3 0 0"/>
    </body>
  </worldbody>
  <actuator><motor name="shoulder_motor" joint="shoulder"/></actuator>
  <custom>
    <tuple name="drives">
      <element objtype="actuator" objname="shoulder_motor"/>
      <element objtype="site" objname="marker"/>
    </tuple>
  </custom>
</mujoco>"""

# Two motors on one hinge, both named by the tuple: which one the tuple meant cannot be kept.
ARM_TWO_MOTORS = """<mujoco model="arm">
  <worldbody>
    <body name="upper" pos="0 0 1">
      <joint name="shoulder" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.05" fromto="0 0 0 0.3 0 0"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="strong" joint="shoulder" gear="10"/>
    <motor name="weak" joint="shoulder"/>
  </actuator>
  <custom><tuple name="drives"><element objtype="actuator" objname="weak"/></tuple></custom>
</mujoco>"""

# A tuple that names a geom of the file's world body.
ARM_WORLD_GEOM = """<mujoco model="arm">
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="upper" pos="0 0 1">
      <joint name="shoulder" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.05" fromto="0 0 0 0.3 0 0"/>
    </body>
  </worldbody>
  <custom><tuple name="ground"><element objtype="geom" objname="floor"/></tuple></custom>
</mujoco>"""


def plane_box_camera():
    scene = ns.Scene()
    scene.add_plane()
    box = scene.add_box((0.2, 0.2, 0.2), pos=(0, 0, 0.15))
    camera = scene.add_camera("eye", pos=(1, 1, 1))
    return scene, box, camera


def tuple_entries(model, name):
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TUPLE, name)
    assert index >= 0
    start, size = int(model.tuple_adr[index]), int(model.tuple_size[index])
    return [(int(model.tuple_objtype[k]), int(model.tuple_objid[k])) for k in range(start, start + size)]


# ------------------------------------------------------------------------------------------------ rollback

def test_a_build_whose_forward_fails_leaves_the_handles_unbound(monkeypatch):
    scene, box, camera = plane_box_camera()

    def fail(self, *args, **kwargs):
        raise RuntimeError("forward failed")

    monkeypatch.setattr(ns.Sim, "forward", fail)
    with pytest.raises(RuntimeError, match="forward failed"):
        scene.build()
    assert not scene.built
    assert not box.bound and not camera.bound
    with pytest.raises(NotBuiltError):
        box.get_pos()
    assert scene.entity("box") is box
    monkeypatch.undo()
    sim = scene.build()
    assert box.bound and camera.bound
    assert sim.entity("box") is box and sim.camera("eye") is camera
    assert box.get_pos().shape == (1, 3)


def test_a_build_whose_warmup_fails_leaves_the_handles_unbound(monkeypatch):
    scene, box, camera = plane_box_camera()

    def fail(self, *args, **kwargs):
        raise RuntimeError("warm-up failed")

    monkeypatch.setattr(ns.Sim, "_warmup", fail)
    with pytest.raises(RuntimeError, match="warm-up failed"):
        scene.build(warmup=True)
    assert not box.bound and not camera.bound


def test_a_camera_missing_from_the_model_is_a_scene_error():
    scene, box, camera = plane_box_camera()
    scene.spec.delete(next(item for item in scene.spec.cameras if item.name == "eye"))
    with pytest.raises(SceneError, match="camera 'eye' is not in the compiled model"):
        scene.build()
    assert not scene.built
    assert not box.bound and not camera.bound


# ------------------------------------------------------------------------------------------------ keyframes

def test_a_failed_compile_keeps_the_source_keyframes():
    scene = ns.Scene(WITH_KEYFRAME)
    scene.add_sphere(0.1, pos=(1, 0, 1))
    sensor = scene.spec.add_sensor(type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_SITE,
                                   objname="nowhere")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(SceneError, match="MuJoCo could not compile the scene"):
            scene.build()
    assert not any("keyframe" in str(item.message) for item in caught)
    assert len(scene.spec.keys) == 1
    assert list(scene.spec.keys[0].qpos) == [0, 0, 2, 1, 0, 0, 0]
    scene.spec.delete(sensor)
    # MuJoCo 4.1 pads a keyframe shorter than the state with qpos0 of the rest, so the key compiles and stays.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sim = scene.build()
    assert not any("keyframe" in str(item.message) for item in caught)
    assert sim.mjmodel.nkey == 1
    np.testing.assert_array_equal(sim.mjmodel.key_qpos[0], [0, 0, 2, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0])


# ------------------------------------------------------------------------------------------------ tuples

def test_a_tuple_follows_the_actuator_that_replaced_its_motor():
    scene = ns.Scene()
    scene.add_plane()
    scene.add_robot(ARM, name="arm", kp=10.0)
    sim = scene.build()
    model = sim.mjmodel
    entries = tuple_entries(model, "arm/drives")
    actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "arm/shoulder")
    assert entries[0] == (int(mujoco.mjtObj.mjOBJ_ACTUATOR), actuator)


def test_a_tuple_naming_one_of_several_replaced_motors_is_refused():
    scene = ns.Scene()
    with pytest.raises(SceneError, match="tuple 'drives' names actuator 'weak'"):
        scene.add_robot(ARM_TWO_MOTORS, name="arm", kp=10.0)
    assert scene.entities() == ()


def test_world_false_keeps_a_site_a_tuple_names():
    scene = ns.Scene()
    scene.add_plane()
    scene.add_robot(ARM, name="arm", world=False)
    model = scene.build().mjmodel
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "arm/marker")
    assert site >= 0
    assert (int(mujoco.mjtObj.mjOBJ_SITE), site) in tuple_entries(model, "arm/drives")


def test_world_false_refuses_a_world_geom_a_tuple_names():
    scene = ns.Scene()
    with pytest.raises(SceneError, match="tuple 'ground'"):
        scene.add_robot(ARM_WORLD_GEOM, name="arm", world=False)


# ------------------------------------------------------------------------------------------------ arguments

@pytest.mark.parametrize("nenv, error", [(-1, InvalidArgumentError), (1.5, InvalidTypeError),
                                         (True, InvalidTypeError)])
def test_a_bad_nenv_is_refused_before_compiling(nenv, error):
    scene, box, _ = plane_box_camera()
    with pytest.raises(error, match="nenv"):
        scene.build(nenv=nenv)
    assert not box.bound


def test_a_time_step_that_is_zero_in_the_dtype_is_a_scene_error():
    scene = ns.Scene(dt=1e-50)
    scene.add_plane()
    with pytest.raises(SceneError, match="float32"):
        scene.build()
    assert scene.build(dtype=np.float64).timestep == pytest.approx(1e-50)
