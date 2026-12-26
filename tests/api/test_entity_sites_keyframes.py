"""Entity sites (names, ids, world positions) and named start poses (keyframes) of plain and scene entities."""

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.entity import Entity
from neuron_sim.errors import InvalidTypeError, NotBuiltError, OutOfRangeError, UnknownNameError
from neuron_sim.sim import Sim

SCENE = """<mujoco>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <site name="origin"/>
    <body name="cart" pos="0 0 1">
      <joint name="slider" type="slide" axis="1 0 0"/>
      <geom type="box" size="0.2 0.1 0.05" mass="1"/>
      <site name="top" pos="0 0 0.05"/>
      <body name="pole" pos="0 0 0.05" euler="0 20 0">
        <joint name="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.6" size="0.03" mass="0.2"/>
        <site name="tip" pos="0 0 0.6"/>
        <site pos="0 0 0.3"/>
      </body>
    </body>
    <body name="ball" pos="1 0 2">
      <freejoint name="ball_free"/>
      <geom size="0.1" mass="0.5"/>
      <site name="center"/>
    </body>
  </worldbody>
  <keyframe>
    <key name="tilted" qpos="0.5 0.3 1 0 2 1 0 0 0" qvel="0.1 0.2 1 0 0 0 0 3"/>
    <key qpos="-0.5 -0.3 1 0 2 0 1 0 0"/>
  </keyframe>
</mujoco>"""

ROBOT = """<mujoco model="hopper">
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="torso" pos="0 0 1">
      <freejoint name="root"/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
      <site name="imu"/>
      <body name="leg">
        <joint name="knee" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.02" mass="0.2"/>
        <site name="foot" pos="0 0 -0.3"/>
      </body>
    </body>
  </worldbody>
  <keyframe>
    <key name="standing" qpos="0.1 0.2 0.7 1 0 0 0 0.3" qvel="0 1 0 0.4 0 0 0.2"/>
  </keyframe>
</mujoco>"""


def _sim(nenv=2):
    return Sim(SCENE, nenv=nenv, device="cpu", dtype=np.float64)


# ------------------------------------------------------------------------------------------------ sites

def test_sites_are_those_on_the_entity_bodies():
    sim = _sim()
    assert sim.entity("cart").sites == ("top", "tip", "site3")    # the unnamed site is called by its id
    assert sim.entity("ball").sites == ("center",)


def test_site_gives_the_model_id():
    sim = _sim()
    model = mujoco.MjModel.from_xml_string(SCENE)
    cart = sim.entity("cart")
    for name in ("top", "tip"):
        assert cart.site(name) == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    assert cart.site("site3") == 3
    assert sim.entity("ball").site("center") == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "center")


def test_get_sites_pos_equals_the_site_xpos_columns():
    sim = _sim()
    sim.write(qpos=np.tile([0.4, -0.6, 1, 0, 2, 1, 0, 0, 0], (2, 1)).astype(np.float64))
    sim.forward()
    cart = sim.entity("cart")
    site_xpos = sim.read("site_xpos")["site_xpos"]
    ids = [cart.site(name) for name in cart.sites]
    np.testing.assert_array_equal(cart.get_sites_pos(), site_xpos[:, ids])
    np.testing.assert_array_equal(cart.get_sites_pos("tip"), site_xpos[:, [cart.site("tip")]])
    np.testing.assert_array_equal(cart.get_sites_pos(["tip", 0]), site_xpos[:, [cart.site("tip"), cart.site("top")]])
    np.testing.assert_array_equal(cart.get_sites_pos("top", env_ids=[1]), site_xpos[1:, [cart.site("top")]])
    assert cart.get_sites_pos().shape == (2, 3, 3)


def test_get_sites_pos_matches_mujoco():
    sim = _sim(nenv=1)
    qpos = np.array([0.4, -0.6, 1, 0, 2, 1, 0, 0, 0], dtype=np.float64)
    sim.write(qpos=qpos[None])
    sim.forward()
    model = mujoco.MjModel.from_xml_string(SCENE)
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(sim.entity("cart").get_sites_pos("tip")[0, 0], data.site("tip").xpos, atol=1e-9)


def test_site_errors():
    cart = _sim().entity("cart")
    with pytest.raises(UnknownNameError, match=r"did you mean 'tip'\?"):
        cart.site("tipp")                             # only 'tip' is close; 'tp' would also suggest 'top'
    with pytest.raises(UnknownNameError):
        cart.site("center")                           # a site of another entity
    with pytest.raises(OutOfRangeError):
        cart.get_sites_pos(3)
    with pytest.raises(InvalidTypeError):
        cart.get_sites_pos(1.5)
    with pytest.raises(NotBuiltError):
        _ = Entity("cart").sites


def test_scene_robot_sites_take_the_prefix_or_not():
    scene = ns.Scene()
    hopper = scene.add_robot(ROBOT, name="hopper", world=False)
    sim = scene.build()
    assert hopper.sites == ("imu", "foot")
    assert hopper.site("foot") == hopper.site("hopper/foot") == sim.names("site").index("hopper/foot")
    np.testing.assert_allclose(hopper.get_sites_pos("imu")[:, 0], hopper.get_pos(), atol=1e-6)


# ------------------------------------------------------------------------------------------------ keyframes

def test_keyframes_of_a_plain_sim_come_from_the_model():
    sim = _sim()
    cart, ball = sim.entity("cart"), sim.entity("ball")
    assert cart.keyframes == ("tilted", "key1")
    tilted = cart.keyframe("tilted")
    np.testing.assert_array_equal(tilted["qpos"], [0.5, 0.3])
    np.testing.assert_array_equal(tilted["qvel"], [0.1, 0.2])
    np.testing.assert_array_equal(ball.keyframe("tilted")["qpos"], [1, 0, 2, 1, 0, 0, 0])
    np.testing.assert_array_equal(ball.keyframe("tilted")["qvel"], [1, 0, 0, 0, 0, 3])
    np.testing.assert_array_equal(cart.keyframe("key1")["qpos"], [-0.5, -0.3])
    np.testing.assert_array_equal(cart.keyframe("key1")["qvel"], [0.0, 0.0])
    np.testing.assert_array_equal(ball.keyframe("key1")["qpos"], [1, 0, 2, 0, 1, 0, 0])


def test_a_keyframe_is_what_reset_to_that_keyframe_gives():
    sim = _sim()
    sim.reset(keyframe=0)
    for name in ("cart", "ball"):
        entity = sim.entity(name)
        np.testing.assert_array_equal(entity.get_qpos(), np.tile(entity.keyframe("tilted")["qpos"], (2, 1)))
        np.testing.assert_array_equal(entity.get_qvel(), np.tile(entity.keyframe("tilted")["qvel"], (2, 1)))


def test_keyframe_returns_new_arrays_of_the_sim_dtype():
    sim = Sim(SCENE, nenv=1, device="cpu", dtype=np.float32)
    cart = sim.entity("cart")
    pose = cart.keyframe("tilted")
    assert pose["qpos"].dtype == np.float32 and pose["qvel"].dtype == np.float32
    pose["qpos"][:] = 9.0
    np.testing.assert_array_equal(cart.keyframe("tilted")["qpos"], np.float32([0.5, 0.3]))


def test_keyframe_of_a_scene_robot_with_a_free_base_moved_by_pos_and_quat():
    turn = (np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0)              # 90 degrees about x: (x, y, z) -> (x, -z, y)
    scene = ns.Scene()
    scene.add_plane()
    hopper = scene.add_robot(ROBOT, name="hopper", pos=(0, 0, 1), quat=turn, world=False)
    sim = scene.build(dtype=np.float64)
    assert sim.mjmodel.nkey == 0
    assert hopper.keyframes == ("standing",)
    pose = hopper.keyframe("standing")
    np.testing.assert_allclose(pose["qpos"][:3], [0.1, -0.7, 1.2], atol=1e-12)
    np.testing.assert_allclose(pose["qpos"][3:7], turn, atol=1e-12)
    np.testing.assert_allclose(pose["qpos"][7], 0.3)
    np.testing.assert_allclose(pose["qvel"], [0, 0, 1, 0.4, 0, 0, 0.2], atol=1e-12)
    hopper.set_qpos(pose["qpos"])
    hopper.set_qvel(pose["qvel"])
    sim.forward()
    np.testing.assert_allclose(hopper.get_pos()[0], [0.1, -0.7, 1.2], atol=1e-12)
    np.testing.assert_allclose(hopper.get_dofs_position("knee"), [[0.3]], atol=1e-12)


def test_an_entity_without_keyframes_has_none():
    sim = Sim(SCENE.split("<keyframe>")[0] + "</mujoco>", nenv=1, device="cpu")
    assert sim.entity("cart").keyframes == ()
    with pytest.raises(UnknownNameError, match="there are none"):
        sim.entity("cart").keyframe("tilted")


def test_an_unknown_keyframe_lists_the_names():
    cart = _sim().entity("cart")
    with pytest.raises(UnknownNameError, match="did you mean 'tilted'") as raised:
        cart.keyframe("tilt")
    assert "key1" in str(raised.value)
    with pytest.raises(UnknownNameError):
        cart.keyframe(0)
    with pytest.raises(NotBuiltError):
        _ = Entity("cart").keyframes
