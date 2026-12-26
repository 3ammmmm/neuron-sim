"""Reset policies: shapes and dtype, draws that repeat per seed, row and episode, ranges and limits respected,
bank rows picked, chains applied in order, and bad arguments refused.

Each policy is called directly, the way ``Sim.reset(policy=...)`` calls it, with a start read from a Sim.
"""

import numpy as np
import pytest

import neuron_sim as ns
import neuron_sim.reset as policies
from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream
from neuron_sim.errors import (
    InvalidArgumentError,
    InvalidTypeError,
    OutOfRangeError,
    ShapeError,
    UnknownNameError,
)

SCENE = """
<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.01"/>
  <worldbody>
    <geom type="plane" size="2 2 0.1"/>
    <body name="arm" pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0" limited="true" range="-0.5 0.5"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.05" mass="1" contype="0" conaffinity="0"/>
      <body name="slider" pos="0 0 -0.5">
        <joint name="slide" type="slide" axis="1 0 0"/>
        <geom type="sphere" size="0.05" mass="0.5" contype="0" conaffinity="0"/>
      </body>
    </body>
    <body name="box" pos="0.5 0 0.5">
      <freejoint name="root"/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
    <body name="ball" pos="-0.5 0 0.5">
      <freejoint name="ball_root"/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <general name="motor" joint="hinge" dyntype="filter" dynprm="0.1"/>
  </actuator>
</mujoco>
"""

DTYPES = [np.float32, np.float64]
RANDOM = ("joint", "free", "bank", "noise")
EVERY = (*RANDOM, "rigid", "chain")


def _sim(nenv=8, dtype=np.float32):
    return ns.Sim(SCENE, nenv=nenv, device="cpu", dtype=dtype)


def _start(sim, ids):
    """The start a reset of ``ids`` builds without overrides: the model start, read back from the Sim."""
    return sim.read("qpos", "qvel", "act", env_ids=ids)


def _episodes(count, value=0):
    return np.full(count, value, dtype=np.uint32)


def _qpos_columns(sim, joint):
    model = sim.mjmodel
    index = model.joint(joint).id
    width = {0: 7, 1: 4}.get(int(model.jnt_type[index]), 1)
    return model.jnt_qposadr[index] + np.arange(width)


def _qvel_columns(sim, joint):
    model = sim.mjmodel
    index = model.joint(joint).id
    width = {0: 6, 1: 3}.get(int(model.jnt_type[index]), 1)
    return model.jnt_dofadr[index] + np.arange(width)


def _bank(sim, size=8, act=False, weights=None, seed=4):
    """A bank of ``size`` distinct states: the model start with a different slide position and velocity."""
    model = sim.mjmodel
    qpos = np.tile(model.qpos0, (size, 1))
    qpos[:, _qpos_columns(sim, "slide")[0]] = np.linspace(-0.4, 0.4, size)
    qvel = np.arange(size * model.nv, dtype=np.float64).reshape(size, model.nv) / 8
    saved = np.linspace(0.0, 1.0, size * model.na).reshape(size, model.na) if act else None
    return policies.StateBank(qpos, qvel, act=saved, weights=weights, seed=seed)


def _policy(name, sim, seed=1):
    if name == "joint":
        return policies.JointUniform(pos=0.2, vel=0.3, seed=seed)
    if name == "free":
        return policies.FreeBody(pos=0.1, rot=0.2, lin=0.3, ang=0.4, seed=seed)
    if name == "bank":
        return _bank(sim, act=True, seed=seed)
    if name == "noise":
        return policies.InitialNoise({("qpos", "slide"): (-0.1, 0.1), ("qvel", "hinge"): (-0.5, 0.5)}, seed=seed)
    if name == "rigid":
        return policies.RigidTransform(rotation=[1.0, 0.0, 0.0, 0.0], translation=[0.1, 0.2, 0.3])
    return policies.Chain(policies.JointUniform(pos=0.1, seed=seed), policies.FreeBody(pos=0.1, seed=seed))


def _close(first, second):
    """Equal keys and values equal to rounding: the same draws reached through other array shapes."""
    assert first.keys() == second.keys()
    for name in first:
        np.testing.assert_allclose(first[name], second[name], rtol=1e-6, atol=1e-6, err_msg=name)


def _same(first, second):
    return first.keys() == second.keys() and all(
        first[name].dtype == second[name].dtype and first[name].tobytes() == second[name].tobytes()
        for name in first)


# ------------------------------------------------------------------------------------------ shapes and dtype


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", EVERY)
def test_result_has_start_shapes_and_dtype_and_start_is_untouched(name, dtype):
    sim = _sim(dtype=dtype)
    ids = np.array([0, 3, 5])
    start = _start(sim, ids)
    before = {key: value.copy() for key, value in start.items()}
    result = _policy(name, sim)(sim, ids, start, _episodes(len(ids)))
    assert result and set(result) <= {"qpos", "qvel", "act"}
    for key, value in result.items():
        assert isinstance(value, np.ndarray)
        assert value.dtype == sim.dtype and value.shape == start[key].shape, key
        assert not np.shares_memory(value, start[key]), key
    assert _same(start, before)


@pytest.mark.parametrize("name", EVERY)
def test_empty_request_returns_empty_rows(name):
    sim = _sim()
    ids = np.zeros(0, dtype=np.intp)
    result = _policy(name, sim)(sim, ids, _start(sim, ids), _episodes(0))
    for key, value in result.items():
        assert value.shape == (0, *_start(sim, [0])[key].shape[1:])


# --------------------------------------------------------------------------------------------- determinism


@pytest.mark.parametrize("name", RANDOM)
def test_same_seed_row_and_episode_repeat_and_another_episode_differs(name):
    sim = _sim()
    ids = np.arange(8)
    start = _start(sim, ids)
    policy = _policy(name, sim, seed=9)
    first = policy(sim, ids, start, _episodes(8, 2))
    assert _same(first, policy(sim, ids, start, _episodes(8, 2)))
    assert _same(first, _policy(name, sim, seed=9)(sim, ids, start, _episodes(8, 2)))
    assert not _same(first, policy(sim, ids, start, _episodes(8, 3)))
    assert not _same(first, _policy(name, sim, seed=10)(sim, ids, start, _episodes(8, 2)))
    assert len(np.unique(np.concatenate((first["qpos"], first["qvel"]), axis=1), axis=0)) > 1


@pytest.mark.parametrize("name", RANDOM)
def test_draw_follows_the_environment_id_not_the_request_order(name):
    sim = _sim()
    ids = np.arange(8)
    start = _start(sim, ids)
    episodes = np.arange(8, dtype=np.uint32)
    policy = _policy(name, sim, seed=6)
    forward = policy(sim, ids, start, episodes)
    backward = policy(sim, ids[::-1].copy(), {key: value[::-1].copy() for key, value in start.items()},
                      episodes[::-1].copy())
    _close(forward, {key: value[::-1] for key, value in backward.items()})
    subset = policy(sim, ids[[5, 2]], {key: value[[5, 2]] for key, value in start.items()}, episodes[[5, 2]])
    _close(subset, {key: value[[5, 2]] for key, value in forward.items()})


def test_draws_come_from_each_policy_s_own_stream_channel():
    sim = _sim(nenv=6, dtype=np.float64)
    ids = np.array([0, 2, 3, 5])
    start = _start(sim, ids)
    episodes = np.array([0, 1, 4, 2], dtype=np.uint32)
    stream = {channel: env_random_stream(7, ids.astype(np.uint32), episodes, channel, np.zeros(4, np.uint64),
                                         size=2, dtype=np.float64)[1]
              for channel in (policies._JOINT_CHANNEL, policies._BANK_CHANNEL)}
    # A [0, 1] range from a zero start makes the position equal to sample 0 of the row.
    slide = _qpos_columns(sim, "slide")[0]
    joint = policies.JointUniform(pos=[[0.0, 1.0]], joints="slide", seed=7)(sim, ids, start, episodes)
    np.testing.assert_array_equal(joint["qpos"][:, slide], stream[policies._JOINT_CHANNEL][:, 0])
    # Two equal weights: the second bank row is drawn exactly when sample 0 is at least one half.
    bank = _bank(sim, size=2, weights=[1.0, 1.0], seed=7)(sim, ids, start, episodes)
    second = bank["qpos"][:, slide] > 0
    np.testing.assert_array_equal(second, stream[policies._BANK_CHANNEL][:, 0] >= 0.5)
    assert len({int(policies._JOINT_CHANNEL), int(policies._BANK_CHANNEL), int(policies._FREE_BODY_CHANNEL)}) == 3


# ------------------------------------------------------------------------------------------- JointUniform


def test_joint_uniform_stays_in_ranges_and_inside_joint_limits():
    sim = _sim(nenv=64, dtype=np.float64)
    ids = np.arange(64)
    start = _start(sim, ids)
    hinge, slide = _qpos_columns(sim, "hinge")[0], _qpos_columns(sim, "slide")[0]
    hinge_v, slide_v = _qvel_columns(sim, "hinge")[0], _qvel_columns(sim, "slide")[0]
    start["qpos"][:, slide] = 0.3
    policy = policies.JointUniform(pos=[1.0, 0.2], vel=[[0.1, 0.2], [-0.3, -0.1]], joints=["hinge", "slide"], seed=5)
    result = policy(sim, ids, start, _episodes(64))
    qpos, qvel = result["qpos"], result["qvel"]
    assert np.all((qpos[:, hinge] >= -0.5) & (qpos[:, hinge] <= 0.5))          # cut to the joint range
    assert qpos[:, hinge].min() < -0.25 and qpos[:, hinge].max() > 0.25
    assert np.all((qpos[:, slide] >= 0.1) & (qpos[:, slide] <= 0.5))           # start 0.3 +- 0.2
    assert np.all((qvel[:, hinge_v] >= 0.1) & (qvel[:, hinge_v] <= 0.2))
    assert np.all((qvel[:, slide_v] >= -0.3) & (qvel[:, slide_v] <= -0.1))
    others = np.setdiff1d(np.arange(sim.mjmodel.nq), [hinge, slide])
    np.testing.assert_array_equal(qpos[:, others], start["qpos"][:, others])


def test_joint_uniform_rows_with_different_starts_use_their_own_start():
    sim = _sim(nenv=4, dtype=np.float64)
    ids = np.arange(4)
    start = _start(sim, ids)
    slide = _qpos_columns(sim, "slide")[0]
    start["qpos"][:, slide] = [0.0, 1.0, 2.0, 1.0]
    result = policies.JointUniform(pos=0.1, joints="slide", seed=1)(sim, ids, start, _episodes(4))
    assert np.all(np.abs(result["qpos"][:, slide] - start["qpos"][:, slide]) <= 0.1 + 1e-12)


def test_joint_uniform_takes_names_or_ids():
    sim = _sim(nenv=4)
    ids = np.arange(4)
    start = _start(sim, ids)
    by_name = policies.JointUniform(pos=0.3, joints="slide", seed=8)(sim, ids, start, _episodes(4))
    by_id = policies.JointUniform(pos=0.3, joints=[sim.mjmodel.joint("slide").id], seed=8)(
        sim, ids, start, _episodes(4))
    assert _same(by_name, by_id)
    slide = _qpos_columns(sim, "slide")[0]
    changed = np.flatnonzero(np.any(by_name["qpos"] != start["qpos"], axis=0))
    np.testing.assert_array_equal(changed, [slide])


# ------------------------------------------------------------------------------------------------ FreeBody


def test_free_body_offsets_stay_in_ranges_in_the_start_frame():
    sim = _sim(nenv=32, dtype=np.float64)
    ids = np.arange(32)
    start = _start(sim, ids)
    box, ball = _qpos_columns(sim, "root"), _qpos_columns(sim, "ball_root")
    box_v = _qvel_columns(sim, "root")
    policy = policies.FreeBody(pos=[0.1, 0.2, 0.0], lin=[[0.5, 1.0], [0.0, 0.0], [-0.2, 0.2]], joints="root", seed=3)
    result = policy(sim, ids, start, _episodes(32))
    offset = result["qpos"][:, box[:3]] - start["qpos"][:, box[:3]]
    assert np.all(np.abs(offset[:, 0]) <= 0.1 + 1e-12) and np.all(np.abs(offset[:, 1]) <= 0.2 + 1e-12)
    np.testing.assert_allclose(offset[:, 2], 0.0, atol=1e-12)
    np.testing.assert_allclose(result["qpos"][:, box[3:]], start["qpos"][:, box[3:]], atol=1e-12)
    linear = result["qvel"][:, box_v[:3]]
    assert np.all((linear[:, 0] >= 0.5 - 1e-12) & (linear[:, 0] <= 1.0 + 1e-12))
    np.testing.assert_allclose(linear[:, 1], 0.0, atol=1e-12)
    assert np.all(np.abs(linear[:, 2]) <= 0.2 + 1e-12)
    np.testing.assert_allclose(result["qvel"][:, box_v[3:]], 0.0, atol=1e-12)
    np.testing.assert_array_equal(result["qpos"][:, ball], start["qpos"][:, ball])


def test_free_body_rotation_keeps_a_unit_quaternion_within_the_angle():
    sim = _sim(nenv=32, dtype=np.float64)
    ids = np.arange(32)
    start = _start(sim, ids)
    quat = _qpos_columns(sim, "root")[3:]
    result = policies.FreeBody(rot=0.3, joints="root", seed=4)(sim, ids, start, _episodes(32))
    turned = result["qpos"][:, quat]
    np.testing.assert_allclose(np.linalg.norm(turned, axis=1), 1.0, atol=1e-12)
    angle = 2 * np.arccos(np.clip(np.abs(turned[:, 0]), 0.0, 1.0))     # the start is the identity
    assert np.all(angle <= 0.3 * np.sqrt(3) + 1e-9) and angle.max() > 0.05


def test_free_body_joints_draw_their_own_samples_and_repeated_rows_agree():
    sim = _sim(nenv=4, dtype=np.float64)
    ids = np.array([1, 1, 2])
    start = _start(sim, ids)
    result = policies.FreeBody(pos=0.1, seed=5)(sim, ids, start, _episodes(3))
    box, ball = _qpos_columns(sim, "root")[:3], _qpos_columns(sim, "ball_root")[:3]
    box_offset = result["qpos"][:, box] - start["qpos"][:, box]
    ball_offset = result["qpos"][:, ball] - start["qpos"][:, ball]
    assert not np.allclose(box_offset, ball_offset)
    np.testing.assert_array_equal(result["qpos"][0], result["qpos"][1])
    assert not np.array_equal(result["qpos"][0], result["qpos"][2])


# ------------------------------------------------------------------------------------------ RigidTransform


def test_rigid_transform_shifts_and_turns_selected_free_bodies():
    sim = _sim(nenv=3, dtype=np.float64)
    ids = np.arange(3)
    start = _start(sim, ids)
    box, ball = _qpos_columns(sim, "root"), _qpos_columns(sim, "ball_root")
    shift = np.array([[0.1, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.3]])
    moved = policies.RigidTransform(rotation=[1.0, 0.0, 0.0, 0.0], translation=shift, bodies="box")(
        sim, ids, start, _episodes(3))
    np.testing.assert_allclose(moved["qpos"][:, box[:3]], start["qpos"][:, box[:3]] + shift, atol=1e-12)
    np.testing.assert_array_equal(moved["qpos"][:, ball], start["qpos"][:, ball])

    half = np.pi / 4
    pivot = start["qpos"][0, box[:3]]
    turned = policies.RigidTransform(rotation=[np.cos(half), 0.0, 0.0, np.sin(half)], translation=[0.0, 0.0, 0.0],
                                     bodies=["box"], pivot=pivot)(sim, ids, start, _episodes(3))
    np.testing.assert_allclose(turned["qpos"][:, box[:3]], start["qpos"][:, box[:3]], atol=1e-12)
    np.testing.assert_allclose(turned["qpos"][:, box[3:]], [[np.cos(half), 0.0, 0.0, np.sin(half)]] * 3, atol=1e-12)


def test_rigid_transform_moves_every_free_body_by_default():
    sim = _sim(nenv=2, dtype=np.float64)
    ids = np.arange(2)
    start = _start(sim, ids)
    moved = policies.RigidTransform(rotation=[1.0, 0.0, 0.0, 0.0], translation=[0.0, 0.0, 1.0])(
        sim, ids, start, _episodes(2))
    for joint in ("root", "ball_root"):
        z = _qpos_columns(sim, joint)[2]
        np.testing.assert_allclose(moved["qpos"][:, z], start["qpos"][:, z] + 1.0, atol=1e-12)


# ----------------------------------------------------------------------------------------------- StateBank


@pytest.mark.parametrize("dtype", DTYPES)
def test_state_bank_picks_bank_rows(dtype):
    sim = _sim(nenv=16, dtype=dtype)
    ids = np.arange(16)
    policy = _bank(sim, act=True)
    result = policy(sim, ids, _start(sim, ids), _episodes(16))
    bank_qpos, bank_qvel, bank_act = (policy.qpos.astype(dtype), policy.qvel.astype(dtype),
                                      policy.act.astype(dtype))
    rows = []
    for qpos, qvel, act in zip(result["qpos"], result["qvel"], result["act"], strict=True):
        row, = np.flatnonzero(np.all(bank_qvel == qvel, axis=1))
        np.testing.assert_array_equal(qpos, bank_qpos[row])
        np.testing.assert_array_equal(act, bank_act[row])
        rows.append(row)
    assert len(set(rows)) > 1


def test_state_bank_follows_weights_and_keeps_act_without_a_saved_act():
    sim = _sim(nenv=8)
    ids = np.arange(8)
    start = _start(sim, ids)
    policy = _bank(sim, size=4, weights=[0.0, 0.0, 1.0, 0.0])
    result = policy(sim, ids, start, _episodes(8))
    assert set(result) == {"qpos", "qvel"}
    np.testing.assert_array_equal(result["qvel"], np.tile(policy.qvel[2].astype(sim.dtype), (8, 1)))


# -------------------------------------------------------------------------------------------- InitialNoise


def test_initial_noise_stays_in_ranges_and_limits():
    sim = _sim(nenv=64, dtype=np.float64)
    ids = np.arange(64)
    start = _start(sim, ids)
    hinge, slide = _qpos_columns(sim, "hinge")[0], _qpos_columns(sim, "slide")[0]
    hinge_v = _qvel_columns(sim, "hinge")[0]
    ranges = {("qpos", "hinge"): (-2.0, 2.0), ("qpos", "slide"): (0.1, 0.2),
              ("qvel", sim.mjmodel.joint("hinge").id): (-1.0, -0.5)}
    result = policies.InitialNoise(ranges, seed=2)(sim, ids, start, _episodes(64))
    eps = 1e-12
    assert np.all(np.abs(result["qpos"][:, hinge]) <= 0.5 + eps)
    assert np.all((result["qpos"][:, slide] >= 0.1 - eps) & (result["qpos"][:, slide] <= 0.2 + eps))
    assert np.all((result["qvel"][:, hinge_v] >= -1.0 - eps) & (result["qvel"][:, hinge_v] <= -0.5 + eps))


# --------------------------------------------------------------------------------------------------- Chain


def _set_slide(value):
    def policy(sim, env_ids, start, episodes):
        qpos = start["qpos"].copy()
        qpos[:, _qpos_columns(sim, "slide")[0]] = value
        return {"qpos": qpos}
    return policy


def _add_slide(value, seen):
    def policy(sim, env_ids, start, episodes):
        seen.append(start["qpos"][:, _qpos_columns(sim, "slide")[0]].copy())
        qpos = start["qpos"].copy()
        qpos[:, _qpos_columns(sim, "slide")[0]] += value
        return {"qpos": qpos}
    return policy


def test_chain_applies_policies_in_order():
    sim = _sim(nenv=2)
    ids = np.arange(2)
    start = _start(sim, ids)
    before = {key: value.copy() for key, value in start.items()}
    slide = _qpos_columns(sim, "slide")[0]
    seen = []
    first = policies.Chain(_set_slide(1.0), _add_slide(1.0, seen))(sim, ids, start, _episodes(2))
    np.testing.assert_array_equal(first["qpos"][:, slide], [2.0, 2.0])
    np.testing.assert_array_equal(seen[-1], [1.0, 1.0])
    second = policies.Chain(_add_slide(1.0, seen), _set_slide(1.0))(sim, ids, start, _episodes(2))
    np.testing.assert_array_equal(second["qpos"][:, slide], [1.0, 1.0])
    assert _same(start, before)
    assert policies.Chain()(sim, ids, start, _episodes(2)) == {}


def test_chain_of_policies_equals_applying_them_one_after_another():
    sim = _sim(nenv=8)
    ids = np.arange(8)
    start = _start(sim, ids)
    bank = _bank(sim, act=True)
    joint = policies.JointUniform(pos=0.05, vel=0.1, seed=3)
    chained = policies.Chain(bank, joint)(sim, ids, start, _episodes(8))
    middle = {**start, **bank(sim, ids, start, _episodes(8))}
    expected = {**bank(sim, ids, start, _episodes(8)), **joint(sim, ids, middle, _episodes(8))}
    assert _same(chained, expected)


# ------------------------------------------------------------------------------------------- bad arguments


@pytest.mark.parametrize("build, error", [
    (lambda: policies.JointUniform(pos=-0.1), InvalidArgumentError),
    (lambda: policies.JointUniform(pos=[[0.2, 0.1]]), InvalidArgumentError),
    (lambda: policies.JointUniform(vel=np.nan), InvalidArgumentError),
    (lambda: policies.JointUniform(pos="wide"), InvalidTypeError),
    (lambda: policies.JointUniform(pos=np.zeros((2, 2, 2))), ShapeError),
    (lambda: policies.JointUniform(pos=[0.1, 0.2, 0.3], joints=["hinge", "slide"]), ShapeError),
    (lambda: policies.JointUniform(seed=-1), InvalidArgumentError),
    (lambda: policies.JointUniform(seed=2**32), InvalidArgumentError),
    (lambda: policies.JointUniform(seed=1.5), InvalidTypeError),
    (lambda: policies.JointUniform(seed=True), InvalidTypeError),
    (lambda: policies.JointUniform(joints=[1.5]), InvalidTypeError),
    (lambda: policies.JointUniform(joints=[]), InvalidArgumentError),
    (lambda: policies.FreeBody(pos=np.ones((3, 3))), ShapeError),
    (lambda: policies.FreeBody(rot=[0.1, 0.2]), ShapeError),
    (lambda: policies.FreeBody(ang=-1.0), InvalidArgumentError),
    (lambda: policies.RigidTransform(rotation=[0.0, 0.0, 0.0, 0.0], translation=[0.0, 0.0, 0.0]),
     InvalidArgumentError),
    (lambda: policies.RigidTransform(rotation=[1.0, 0.0, 0.0], translation=[0.0, 0.0, 0.0]), ShapeError),
    (lambda: policies.RigidTransform(rotation=[1.0, 0.0, 0.0, 0.0], translation=[np.inf, 0.0, 0.0]),
     InvalidArgumentError),
    (lambda: policies.StateBank(np.zeros((2, 3)), np.zeros((3, 2))), ShapeError),
    (lambda: policies.StateBank(np.zeros((0, 3)), np.zeros((0, 2))), ShapeError),
    (lambda: policies.StateBank(np.zeros((2, 3)), np.zeros((2, 2)), weights=[1.0, -1.0]), InvalidArgumentError),
    (lambda: policies.StateBank(np.zeros((2, 3)), np.zeros((2, 2)), weights=[0.0, 0.0]), InvalidArgumentError),
    (lambda: policies.StateBank(np.zeros((2, 3)), np.zeros((2, 2)), weights=[1.0]), ShapeError),
    (lambda: policies.InitialNoise({("ctrl", 0): (0.0, 1.0)}), InvalidArgumentError),
    (lambda: policies.InitialNoise({("qpos", 0): (1.0, 0.0)}), InvalidArgumentError),
    (lambda: policies.InitialNoise({("qpos", 0): (0.0, 1.0, 2.0)}), ShapeError),
    (lambda: policies.InitialNoise({("qpos", 0.5): (0.0, 1.0)}), InvalidTypeError),
    (lambda: policies.InitialNoise([("qpos", 0)]), InvalidTypeError),
    (lambda: policies.Chain(3), InvalidTypeError),
])
def test_bad_arguments_are_refused_when_built(build, error):
    with pytest.raises(error):
        build()


def _wrong_field(sim, env_ids, start, episodes):
    return {"ctrl": np.zeros((len(env_ids), 1), sim.dtype)}


def _not_a_mapping(sim, env_ids, start, episodes):
    return [start["qpos"]]


@pytest.mark.parametrize("make, error", [
    (lambda sim: policies.JointUniform(pos=0.1, joints="nope"), UnknownNameError),
    (lambda sim: policies.JointUniform(pos=0.1, joints="root"), InvalidArgumentError),
    (lambda sim: policies.JointUniform(pos=0.1, joints=99), OutOfRangeError),
    (lambda sim: policies.JointUniform(pos=0.1, joints=["hinge", 0]), InvalidArgumentError),
    (lambda sim: policies.JointUniform(pos=[0.1, 0.2, 0.3]), ShapeError),
    (lambda sim: policies.FreeBody(pos=0.1, joints="hinge"), InvalidArgumentError),
    (lambda sim: policies.FreeBody(pos=0.1, joints="nope"), UnknownNameError),
    (lambda sim: policies.RigidTransform(rotation=[1.0, 0.0, 0.0, 0.0], translation=[0.0, 0.0, 0.0],
                                         bodies="arm"), InvalidArgumentError),
    (lambda sim: policies.RigidTransform(rotation=[1.0, 0.0, 0.0, 0.0], translation=[0.0, 0.0, 0.0],
                                         bodies="nope"), UnknownNameError),
    (lambda sim: policies.RigidTransform(rotation=[1.0, 0.0, 0.0, 0.0], translation=np.zeros((5, 3))),
     ShapeError),
    (lambda sim: policies.StateBank(np.zeros((2, sim.mjmodel.nq + 1)), np.zeros((2, sim.mjmodel.nv))), ShapeError),
    (lambda sim: policies.InitialNoise({("qpos", "root"): (0.0, 0.1)}), InvalidArgumentError),
    (lambda sim: policies.InitialNoise({("qpos", "nope"): (0.0, 0.1)}), UnknownNameError),
    (lambda sim: policies.InitialNoise({("qpos", "hinge"): (0.0, 0.1), ("qpos", 0): (0.0, 0.1)}),
     InvalidArgumentError),
    (lambda sim: policies.InitialNoise({("qpos", "hinge"): (1.0, 2.0)}), InvalidArgumentError),
    (lambda sim: policies.Chain(_wrong_field), InvalidArgumentError),
    (lambda sim: policies.Chain(_not_a_mapping), InvalidTypeError),
])
def test_bad_arguments_are_refused_when_called(make, error):
    sim = _sim(nenv=3)
    ids = np.arange(3)
    with pytest.raises(error):
        make(sim)(sim, ids, _start(sim, ids), _episodes(3))


def test_start_far_outside_the_joint_range_is_refused():
    sim = _sim(nenv=2)
    ids = np.arange(2)
    start = _start(sim, ids)
    start["qpos"][:, _qpos_columns(sim, "hinge")[0]] = 2.0
    with pytest.raises(InvalidArgumentError):
        policies.JointUniform(pos=0.1, joints="hinge")(sim, ids, start, _episodes(2))


@pytest.mark.parametrize("name", EVERY)
def test_bad_requests_are_refused(name):
    sim = _sim(nenv=3)
    ids = np.arange(3)
    start = _start(sim, ids)
    policy = _policy(name, sim)
    with pytest.raises(InvalidArgumentError):
        policy(sim, ids, {"act": start["act"]}, _episodes(3))
    with pytest.raises(InvalidTypeError):
        policy(sim, ids, {**start, "qpos": start["qpos"].astype(np.float64)}, _episodes(3))
    with pytest.raises(ShapeError):
        policy(sim, ids, {**start, "qpos": start["qpos"][:2]}, _episodes(3))
    with pytest.raises(ShapeError):
        policy(sim, ids, start, _episodes(2))
    with pytest.raises(OutOfRangeError):
        policy(sim, np.array([0, 1, 7]), start, _episodes(3))
    with pytest.raises(InvalidTypeError):
        policy(sim, np.array([0.0, 1.0, 2.0]), start, _episodes(3))
