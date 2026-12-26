"""Entity handles: name lookups, state access per environment, base pose and velocity, link poses."""

import inspect

import mujoco
import numpy as np
import pytest

from neuron_sim.entity import Entity, JointInfo, lookup
from neuron_sim.errors import (
    ControlError,
    InvalidTypeError,
    NotBuiltError,
    OutOfRangeError,
    ShapeError,
    UnknownNameError,
)
from neuron_sim.sim import Sim

SCENE = """
<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="implicitfast"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="cart" pos="0 0 1">
      <joint name="slider" type="slide" axis="1 0 0" range="-2 2" limited="true"/>
      <geom type="box" size="0.2 0.1 0.05" mass="1"/>
      <body name="pole" pos="0.05 0 0.05" euler="0 0 0.5235987755982988">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.6" size="0.03" mass="0.2"/>
      </body>
    </body>
    <body name="ball" pos="1 0 2">
      <freejoint name="ball_free"/>
      <geom type="sphere" size="0.1" mass="0.5" pos="0.05 0.02 0"/>
    </body>
    <body name="arm" pos="0 2 1">
      <joint name="shoulder" type="ball"/>
      <geom type="capsule" fromto="0 0 0 0.1 0 -0.3" size="0.04" mass="1"/>
      <body name="forearm" pos="0.1 0 -0.3">
        <joint name="elbow" type="hinge" axis="0 1 0" range="-1 1" limited="true"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.03" mass="0.5"/>
      </body>
    </body>
    <body name="post" pos="-1 0 0.5">
      <geom type="box" size="0.1 0.1 0.5"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="push" joint="slider"/>
  </actuator>
</mujoco>
"""

PREFIXED = """
<mujoco>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="bot/base" pos="0 0 0.5">
      <joint name="bot/rail" type="slide" axis="1 0 0"/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
      <body name="bot/link" pos="0 0 0.2">
        <joint name="bot/elbow" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.3" size="0.02" mass="0.3"/>
      </body>
    </body>
    <body name="crate" pos="1 0 0.5">
      <joint name="crate_slide" type="slide" axis="0 1 0"/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="crate_push" joint="crate_slide"/>
    <motor name="bot/elbow_motor" joint="bot/elbow"/>
    <motor name="bot/rail_motor" joint="bot/rail"/>
    <motor name="bot/helper" joint="crate_slide"/>
  </actuator>
</mujoco>
"""

# qpos columns: slider 0, hinge 1, ball_free 2-8, shoulder 9-12, elbow 13; dofs: slider 0, hinge 1,
# ball_free 2-7, shoulder 8-10, elbow 11.
NQ, NV = 14, 12


def _quat(*values):
    q = np.asarray(values, dtype=np.float64)
    return q / np.linalg.norm(q)


QPOS = np.concatenate([[0.3, 0.4], [0.2, -0.1, 1.7], _quat(0.9, 0.1, -0.2, 0.3), _quat(0.8, -0.3, 0.2, 0.1), [0.25]])
QVEL = np.array([0.7, -1.3, 0.4, -0.2, 0.9, 1.1, -0.6, 0.8, 0.5, -0.7, 0.3, 1.2])


def _sim(nenv=2, xml=SCENE):
    return Sim(xml, nenv=nenv, device="cpu", dtype=np.float64)


def _mujoco_state(qpos=QPOS, qvel=QVEL, xml=SCENE):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    mujoco.mj_forward(model, data)
    return model, data


def _object_velocity(model, data, body):
    """``(angular, linear)`` world-frame velocity of a body origin, as MuJoCo computes it.

    ``mjOBJ_XBODY`` is the body frame (origin ``xpos``); ``mjOBJ_BODY`` would be the inertial frame at ``xipos``.
    """
    result = np.zeros(6)
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, body_id, result, 0)
    return result[:3], result[3:]


def _set_state(sim, qpos=QPOS, qvel=QVEL):
    n = sim.nenv
    sim.write(qpos=np.tile(qpos, (n, 1)).astype(sim.dtype), qvel=np.tile(qvel, (n, 1)).astype(sim.dtype))
    sim.forward()


# --------------------------------------------------------------------------------------------------- lookups


def test_entity_handle_is_cached():
    sim = _sim()
    cart = sim.entity("cart")
    assert sim.entity("cart") is cart
    assert cart.bound and cart.sim is sim
    assert cart.name == "cart" and cart.prefix == ""


def test_entity_return_annotation_names_deformable_handles():
    # Both annotations are strings (postponed evaluation); a deformable body's handle comes back too.
    for function in (Sim.entity, lookup):
        annotation = inspect.signature(function).return_annotation
        assert isinstance(annotation, str)
        assert "Entity" in annotation and "DeformableEntity" in annotation


def test_top_level_bodies_are_entities():
    sim = _sim()
    assert tuple(sim.entities()) == ("cart", "ball", "arm", "post")


def test_links_joints_and_dof_names():
    sim = _sim()
    cart, ball, arm = sim.entity("cart"), sim.entity("ball"), sim.entity("arm")
    assert cart.links == ("cart", "pole")
    assert cart.joints == ("slider", "hinge")
    assert cart.dof_names == ("slider", "hinge")
    assert cart.actuators == ("push",)
    assert (cart.n_links, cart.n_joints, cart.n_dofs, cart.n_qpos) == (2, 2, 2, 2)
    assert ball.dof_names == tuple(f"ball_free:{k}" for k in range(6))
    assert (ball.n_dofs, ball.n_qpos) == (6, 7)
    assert arm.links == ("arm", "forearm")
    assert arm.dof_names == ("shoulder:0", "shoulder:1", "shoulder:2", "elbow")
    assert (arm.n_dofs, arm.n_qpos) == (4, 5)
    assert arm.base_link == "arm" and cart.base_link == "cart"
    assert ball.is_free and not cart.is_free and not arm.is_free
    assert repr(cart) == "Entity('cart', links=2, dofs=2, actuators=1)"


def test_dofs_expansion():
    arm = _sim().entity("arm")
    np.testing.assert_array_equal(arm.dofs(), np.arange(4))
    np.testing.assert_array_equal(arm.dofs("shoulder"), [0, 1, 2])
    np.testing.assert_array_equal(arm.dofs(["elbow", "shoulder:1", 0]), [3, 1, 0])
    np.testing.assert_array_equal(arm.dofs(np.array([2, 3])), [2, 3])
    assert arm.dofs([]).shape == (0,)
    with pytest.raises(OutOfRangeError):
        arm.dofs(4)
    with pytest.raises(UnknownNameError, match="did you mean 'elbow'"):
        arm.dofs("elbw")


def test_joint_info():
    sim = _sim()
    cart, ball, arm = sim.entity("cart"), sim.entity("ball"), sim.entity("arm")
    assert arm.joint("elbow") == JointInfo(name="elbow", type="hinge", qpos=(13,), dofs=(3,), range=(-1.0, 1.0),
                                           qvel=(11,))
    assert arm.joint("shoulder") == JointInfo(name="shoulder", type="ball", qpos=(9, 10, 11, 12), dofs=(0, 1, 2),
                                              range=None, qvel=(8, 9, 10))
    assert ball.joint("ball_free") == JointInfo(name="ball_free", type="free", qpos=tuple(range(2, 9)),
                                                dofs=tuple(range(6)), range=None, qvel=tuple(range(2, 8)))
    assert cart.joint("slider").range == (-2.0, 2.0)
    assert cart.joint("hinge").type == "hinge" and cart.joint("hinge").qpos == (1,)
    assert cart.joint("hinge").qvel == (1,) and cart.joint("slider").qvel == (0,)


def test_link_ids_match_the_model():
    sim = _sim()
    model = mujoco.MjModel.from_xml_string(SCENE)
    cart = sim.entity("cart")
    for name in ("cart", "pole"):
        assert cart.link(name) == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def test_prefixed_entity_local_and_full_names():
    sim = Sim(PREFIXED, nenv=2, device="cpu", dtype=np.float64)
    sim._entity_specs["bot"] = ("bot/", ("bot/base",))
    bot = sim.entity("bot")
    assert "bot" in sim.entities()
    model = mujoco.MjModel.from_xml_string(PREFIXED)
    assert bot.prefix == "bot/"
    assert bot.links == ("base", "link")
    assert bot.joints == ("rail", "elbow")
    assert bot.dof_names == ("rail", "elbow")
    # joint actuators of the entity, then the prefixed actuator that drives another body, in id order
    assert bot.actuators == ("elbow_motor", "rail_motor", "helper")
    assert bot.base_link == "base"
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bot/base")
    assert bot.link("base") == bot.link("bot/base") == base_id
    assert bot.joint("bot/elbow") == bot.joint("elbow")
    assert bot.joint("bot/elbow").name == "elbow"
    np.testing.assert_array_equal(bot.dofs(["bot/elbow", "rail"]), [1, 0])
    assert bot.control_kinds() == {"rail": ("force",), "elbow": ("force",)}
    assert bot.get_ctrl().shape == (2, 3)
    with pytest.raises(UnknownNameError, match="did you mean 'elbow'"):
        bot.joint("bot/elbo")


# --------------------------------------------------------------------------------------------------- state


def test_get_and_set_qpos_with_env_ids():
    sim = _sim(nenv=3)
    cart = sim.entity("cart")
    before = sim.read("qpos")["qpos"]
    cart.set_qpos([0.5, -0.2], env_ids=[1])
    after = sim.read("qpos")["qpos"]
    expected = before.copy()
    expected[1, :2] = [0.5, -0.2]
    np.testing.assert_array_equal(after, expected)
    np.testing.assert_array_equal(cart.get_qpos(env_ids=[1, 2]), [[0.5, -0.2], [0.0, 0.0]])
    assert cart.get_qpos().shape == (3, 2)
    assert cart.get_qpos().dtype == np.float64


def test_get_and_set_qvel_with_env_ids():
    sim = _sim(nenv=3)
    cart = sim.entity("cart")
    cart.set_qvel([[1.0, 2.0], [3.0, 4.0]], env_ids=[0, 2])
    qvel = sim.read("qvel")["qvel"]
    np.testing.assert_array_equal(qvel[:, :2], [[1.0, 2.0], [0.0, 0.0], [3.0, 4.0]])
    np.testing.assert_array_equal(qvel[:, 2:], 0.0)
    np.testing.assert_array_equal(cart.get_qvel(env_ids=[2]), [[3.0, 4.0]])


def test_set_qpos_zero_velocity_touches_only_the_entity():
    sim = _sim()
    ball, arm = sim.entity("ball"), sim.entity("arm")
    ball.set_qvel(np.arange(1.0, 7.0))
    arm.set_qvel([0.1, 0.2, 0.3, 0.4])
    ball.set_qpos(np.concatenate([[0.0, 0.0, 3.0], _quat(1, 0, 0, 0)]), zero_velocity=True)
    np.testing.assert_array_equal(ball.get_qvel(), np.zeros((2, 6)))
    np.testing.assert_array_equal(arm.get_qvel(), np.tile([0.1, 0.2, 0.3, 0.4], (2, 1)))


def test_set_qpos_without_zero_velocity_keeps_velocity():
    sim = _sim()
    cart = sim.entity("cart")
    cart.set_qvel([1.0, -1.0])
    cart.set_qpos([0.1, 0.2])
    np.testing.assert_array_equal(cart.get_qvel(), np.tile([1.0, -1.0], (2, 1)))


def test_dofs_position_and_velocity():
    sim = _sim()
    arm = sim.entity("arm")
    arm.set_qvel([0.1, 0.2, 0.3, 0.4])
    arm.set_dofs_position([0.25])  # the hinge only; its velocity is zeroed by default
    np.testing.assert_array_equal(arm.get_dofs_position(), np.full((2, 1), 0.25))
    np.testing.assert_array_equal(arm.get_qvel(), np.tile([0.1, 0.2, 0.3, 0.0], (2, 1)))
    arm.set_dofs_velocity([[0.5], [0.6]], ["elbow"])
    np.testing.assert_array_equal(arm.get_dofs_velocity("elbow"), [[0.5], [0.6]])
    np.testing.assert_array_equal(arm.get_dofs_velocity("shoulder"), np.tile([0.1, 0.2, 0.3], (2, 1)))
    arm.set_dofs_position([0.1], "elbow", env_ids=[1], zero_velocity=False)
    np.testing.assert_array_equal(arm.get_dofs_position("elbow"), [[0.25], [0.1]])
    np.testing.assert_array_equal(arm.get_dofs_velocity("elbow"), [[0.5], [0.6]])


def test_dofs_position_refuses_ball_dofs():
    arm = _sim().entity("arm")
    with pytest.raises(ControlError, match="get_qpos"):
        arm.get_dofs_position(["shoulder:0"])
    with pytest.raises(ControlError, match="set_qpos"):
        arm.set_dofs_position([0.1, 0.2, 0.3], "shoulder")
    with pytest.raises(ControlError):
        _sim().entity("ball").get_dofs_position(0)


def test_setters_check_shapes():
    sim = _sim()
    cart = sim.entity("cart")
    with pytest.raises(ShapeError, match=r"qpos must have shape \(2, 2\) or \(2,\), got \(3,\)"):
        cart.set_qpos([1.0, 2.0, 3.0])
    with pytest.raises(ShapeError):
        cart.set_qvel(np.zeros((3, 2)))
    with pytest.raises(ValueError):  # ShapeError is a ValueError
        cart.set_dofs_position(np.zeros(5))


def test_setters_refuse_a_ragged_sequence_with_shape_error():
    sim = _sim()
    cart = sim.entity("cart")
    before = sim.read("qpos")["qpos"]
    with pytest.raises(ShapeError, match=r"^position must have shape \(2, 2\) or \(2,\), got a ragged sequence$"):
        cart.set_dofs_position([[0.1], [0.2, 0.3]])
    with pytest.raises(ShapeError, match="^qvel must have shape"):
        cart.set_qvel([[0.1, 0.2], [0.3]])
    np.testing.assert_array_equal(sim.read("qpos")["qpos"], before)


def test_setters_refuse_values_that_are_not_numbers():
    sim = _sim()
    cart = sim.entity("cart")
    with pytest.raises(InvalidTypeError, match=r"^ctrl must be numbers, got '1\.0x'$") as raised:
        cart.control("1.0x")
    assert isinstance(raised.value, TypeError)
    with pytest.raises(InvalidTypeError, match="^qpos must be numbers"):
        cart.set_qpos({"slider": 0.1})
    with pytest.raises(InvalidTypeError, match="^pos must be numbers"):
        sim.entity("ball").set_pos(["a", "b", "c"])


# --------------------------------------------------------------------------------------------------- base


def test_free_base_pose_comes_from_qpos():
    sim = _sim()
    ball = sim.entity("ball")
    quat = _quat(0.9, 0.1, -0.2, 0.3)
    ball.set_qpos(np.concatenate([[0.3, -0.4, 1.5], quat]))
    np.testing.assert_array_equal(ball.get_pos(), np.tile([0.3, -0.4, 1.5], (2, 1)))
    np.testing.assert_allclose(ball.get_quat(), np.tile(quat, (2, 1)), rtol=0, atol=1e-15)
    ball.set_pos([1.0, 2.0, 3.0], env_ids=[0])
    np.testing.assert_array_equal(ball.get_pos(), [[1.0, 2.0, 3.0], [0.3, -0.4, 1.5]])
    ball.set_quat([2.0, 0.0, 0.0, 0.0], env_ids=[1])
    np.testing.assert_allclose(ball.get_quat(env_ids=[1]), [[1.0, 0.0, 0.0, 0.0]], rtol=0, atol=1e-15)


def test_set_pos_zero_velocity_clears_the_base_velocity():
    sim = _sim()
    ball = sim.entity("ball")
    ball.set_qvel(np.arange(1.0, 7.0))
    ball.set_pos([0.0, 0.0, 1.0], zero_velocity=True)
    np.testing.assert_array_equal(ball.get_qvel(), np.zeros((2, 6)))


def test_free_base_velocity_matches_mujoco():
    model, data = _mujoco_state()
    sim = _sim()
    _set_state(sim)
    ball = sim.entity("ball")
    angular, linear = _object_velocity(model, data, "ball")
    np.testing.assert_allclose(ball.get_vel(), np.tile(linear, (2, 1)), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ball.get_ang(), np.tile(angular, (2, 1)), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ball.get_pos(), np.tile(data.xpos[model.body("ball").id], (2, 1)), atol=1e-12)


def test_slide_rooted_base_velocity_matches_mujoco():
    model, data = _mujoco_state()
    sim = _sim()
    _set_state(sim)
    cart = sim.entity("cart")
    angular, linear = _object_velocity(model, data, "cart")
    np.testing.assert_allclose(cart.get_vel(), np.tile(linear, (2, 1)), rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(cart.get_ang(), np.tile(angular, (2, 1)), rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(cart.get_pos(), np.tile(data.xpos[model.body("cart").id], (2, 1)), atol=1e-9)
    np.testing.assert_allclose(cart.get_quat(), np.tile(data.xquat[model.body("cart").id], (2, 1)), atol=1e-9)


def test_ball_rooted_base_velocity_matches_mujoco():
    model, data = _mujoco_state()
    sim = _sim()
    _set_state(sim)
    arm = sim.entity("arm")
    angular, linear = _object_velocity(model, data, "arm")
    assert np.linalg.norm(angular) > 0.1
    np.testing.assert_allclose(arm.get_vel(), np.tile(linear, (2, 1)), rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(arm.get_ang(), np.tile(angular, (2, 1)), rtol=1e-8, atol=1e-9)


def test_welded_base_has_zero_velocity():
    sim = _sim()
    _set_state(sim)
    post = sim.entity("post")
    assert not post.is_free and post.n_dofs == 0
    np.testing.assert_array_equal(post.get_vel(), np.zeros((2, 3)))
    np.testing.assert_array_equal(post.get_ang(), np.zeros((2, 3)))
    np.testing.assert_allclose(post.get_pos(), np.tile([-1.0, 0.0, 0.5], (2, 1)), atol=1e-12)


def test_set_pos_needs_a_free_base():
    sim = _sim()
    with pytest.raises(ControlError, match="free"):
        sim.entity("cart").set_pos([0.0, 0.0, 0.0])
    with pytest.raises(ControlError):
        sim.entity("arm").set_quat([1.0, 0.0, 0.0, 0.0])


def test_links_pose_matches_mujoco():
    model, data = _mujoco_state()
    sim = _sim()
    _set_state(sim)
    arm = sim.entity("arm")
    ids = [model.body(name).id for name in ("arm", "forearm")]
    np.testing.assert_allclose(arm.get_links_pos(), np.tile(data.xpos[ids], (2, 1, 1)), atol=1e-9)
    np.testing.assert_allclose(arm.get_links_quat(), np.tile(data.xquat[ids], (2, 1, 1)), atol=1e-9)
    forearm = arm.get_links_quat(["forearm"], env_ids=[1])
    assert forearm.shape == (1, 1, 4)
    np.testing.assert_allclose(forearm[0, 0], data.xquat[ids[1]], atol=1e-9)
    np.testing.assert_allclose(arm.get_links_pos([1, "arm"])[0], data.xpos[[ids[1], ids[0]]], atol=1e-9)


# --------------------------------------------------------------------------------------------------- errors


def test_unknown_entity_suggests_a_name():
    sim = _sim()
    with pytest.raises(UnknownNameError, match="did you mean 'cart'") as raised:
        sim.entity("crat")
    assert isinstance(raised.value, KeyError)


@pytest.mark.parametrize("name", [["cart"], ("cart",), 3, None])
def test_entity_name_that_is_not_a_string_is_a_type_error(name):
    sim = _sim()
    with pytest.raises(InvalidTypeError, match="entity name must be a string") as raised:
        sim.entity(name)
    assert isinstance(raised.value, TypeError)
    with pytest.raises(InvalidTypeError, match="entity name must be a string"):
        lookup(sim, name)


def test_unknown_joint_suggests_a_name():
    cart = _sim().entity("cart")
    with pytest.raises(UnknownNameError, match="did you mean 'hinge'"):
        cart.joint("hinj")
    with pytest.raises(UnknownNameError, match="did you mean 'pole'"):
        cart.link("pol")


def test_unbound_entity_raises_not_built():
    entity = Entity("x")
    assert entity.name == "x" and not entity.bound
    assert repr(entity) == "Entity('x', not built)"
    with pytest.raises(NotBuiltError, match="scene.build"):
        _ = entity.links
    with pytest.raises(NotBuiltError):
        _ = entity.sim
    with pytest.raises(NotBuiltError):
        entity.get_qpos()
    with pytest.raises(RuntimeError):  # NotBuiltError is a RuntimeError
        entity.control_dofs_position([0.0])
