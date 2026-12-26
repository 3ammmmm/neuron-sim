# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/scan_test.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Static-table versions of the upstream inline joint and actuator models.
"""

from unittest import mock

import mujoco
import numpy as np
import pytest

from neuron_sim.primitives import scan
from neuron_sim.runtime import tree
from neuron_sim.types import Model, Option

_MULTI_DOF_XML = """
<mujoco>
  <compiler inertiafromgeom="true"/>
  <worldbody>
    <body>
      <joint type="free"/>
      <geom size=".15" mass="1" type="sphere"/>
      <body>
        <joint axis="1 0 0" pos="1 0 0" type="ball"/>
        <geom size=".15" mass="2" type="sphere"/>
      </body>
      <body>
        <joint axis="1 0 0" pos="2 0 0" type="hinge"/>
        <joint axis="0 1 0" pos="3 0 0" type="slide"/>
        <geom size=".15" mass="3" type="sphere"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

_MULTI_ACT_XML = """
<mujoco>
  <option timestep="0.02"/>
  <compiler autolimits="true"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <body pos="0 0 -0.5">
      <joint type="free" name="joint0" range="-37.81 86.15"/>
      <geom pos="0 0.5 0" size=".15" mass="1" type="sphere"/>
      <body pos="0 0 -0.5">
        <joint axis="1 0 0" type="hinge" name="joint1" range="-32.88 5.15" actuatorfrcrange="-0.48 0.72"/>
        <geom pos="0 0.5 0" size=".15" mass="1" type="sphere"/>
        <body pos="0 0 -0.5">
          <joint axis="0 1 0" type="slide" name="joint2" range="-83.31 54.77"/>
          <joint axis="1 0 0" type="slide" name="joint3" range="-87.84 60.58" actuatorfrcrange="-0.62 0.28"/>
          <joint axis="0 1 0" type="hinge" name="joint4" range="-49.96 83.03" actuatorfrcrange="-0.01 0.64"/>
          <geom pos="0 0.5 0" size=".15" mass="1" type="sphere"/>
          <body pos="0 0 -0.5">
            <joint axis="1 0 0" type="slide" name="joint5" range="-1.53 87.07" actuatorfrcrange="-0.06 0.26"/>
            <joint axis="0 1 0" type="slide" name="joint6" range="-63.57 9.95"/>
            <joint axis="1 0 0" type="hinge" name="joint7" range="-22.50 41.20" actuatorfrcrange="-0.41 0.84"/>
            <geom pos="0 0.5 0" size=".15" mass="1" type="sphere"/>
            <body pos="0 0 -0.5">
              <joint axis="0 1 0" type="hinge" name="joint8" range="-34.67 72.56"/>
              <joint axis="1 0 0" type="hinge" name="joint9" range="-1.81 16.22" actuatorfrcrange="-0.41 0.14"/>
              <joint axis="1 0 0" type="ball" name="joint10" range="0.00 6.02" actuatorfrcrange="-0.74 0.12"/>
              <geom pos="0 0.5 0" size=".15" mass="1" type="sphere"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position joint="joint6" gear="1"/>
    <intvelocity joint="joint1" kp="2000" actrange="-0.7 2.3"/>
    <motor joint="joint3" gear="42"/>
    <velocity joint="joint2" kv="123"/>
    <position joint="joint0" ctrlrange="-0.9472 0.9472"/>
    <intvelocity joint="joint7" kp="2000" actrange="-0.7 2.3"/>
    <general joint="joint5" ctrlrange="0.1 2.34346" biastype="affine" gainprm="35 0 0" biasprm="0 -35 -0.65"/>
    <general joint="joint4" ctrlrange="0.1 2.34346" biastype="affine" gainprm="35 0 0" biasprm="0 -35 -0.65"/>
  </actuator>
</mujoco>
"""


def _model(xml, dtype=np.float64):
    compiled = mujoco.MjModel.from_xml_string(xml)
    names = (
        "body_parentid",
        "jnt_type",
        "jnt_bodyid",
        "jnt_pos",
        "jnt_qposadr",
        "jnt_dofadr",
        "dof_parentid",
        "dof_bodyid",
        "dof_jntid",
        "actuator_biastype",
        "actuator_gaintype",
        "actuator_dyntype",
        "actuator_trntype",
        "actuator_trnid",
        "actuator_actnum",
        "actuator_actadr",
        "actuator_gear",
        "sensor_type",
        "wrap_type",
        "cam_mode",
        "cam_targetbodyid",
    )
    sizes = {name: getattr(compiled, name) for name in ("nbody", "nv", "njnt", "nq", "nu", "na", "ncam")}
    arrays = {name: getattr(compiled, name).copy() for name in names}
    return Model(Option(), sizes, arrays, {}, dtype)


def _lists(levels):
    return [level.tolist() for level in levels]


def test_flat_joints():
    model = _model(_MULTI_DOF_XML)
    assert _lists(tree.body_levels(model)) == [[0], [1], [2, 3]]
    groups = tree.body_groups(model)
    assert [set(group) for group in groups] == [{()}, {(0,)}, {(1,), (3, 2)}]
    assert _lists(group for level in groups for group in level.values()) == [[0], [1], [2], [3]]
    joint_groups = tree.type_groups(model, "joint")
    assert {kind: ids.tolist() for kind, ids in joint_groups.items()} == {0: [0], 1: [1], 2: [3], 3: [2]}
    body_groups = tree.type_groups(model, "body")
    assert {kind: ids.tolist() for kind, ids in body_groups.items()} == {(): [0], (0,): [1], (1,): [2], (3, 2): [3]}
    actual = np.repeat(np.arange(model.nbody)[:, None], 2, axis=1)
    for level in groups:
        for joint_types, bodies in level.items():
            actual[bodies] += sum(joint_types)
    np.testing.assert_array_equal(actual, [[0, 0], [1, 1], [3, 3], [8, 8]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_body_tree(dtype, nenv):
    model = _model(_MULTI_DOF_XML, dtype)
    local = np.arange(model.nbody, dtype=dtype)
    for body in range(model.nbody):
        local[body] += model.jnt_pos[model.jnt_bodyid == body].sum()
    local = np.broadcast_to(local[:, None, None], (model.nbody, nenv, 2)).copy()

    def callback(bodies, carry):
        return local[bodies] + (0 if carry is None else carry)

    down = scan.sweep_down(model, callback)
    up = scan.sweep_up(model, callback)
    np.testing.assert_array_equal(down, np.broadcast_to(np.array([0, 1, 4, 9])[:, None, None], local.shape))
    np.testing.assert_array_equal(up, np.broadcast_to(np.array([12, 12, 3, 8])[:, None, None], local.shape))
    assert down.dtype == up.dtype == dtype
    np.testing.assert_array_equal(local[:, 0, 0], [0, 1, 3, 8])


def test_dof_levels():
    model = _model(_MULTI_DOF_XML)
    levels = tree.dof_levels(model)
    assert _lists(levels) == [[0], [1], [2], [3], [4], [5], [6, 9], [7, 10], [8]]
    depth = {int(dof): depth for depth, level in enumerate(levels) for dof in level}
    assert sorted(depth) == list(range(model.nv))
    for dof, parent in enumerate(model.dof_parentid):
        assert depth[dof] == (0 if parent == -1 else depth[int(parent)] + 1)


def test_scan_actuators(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = _model(_MULTI_ACT_XML)
    groups = tree.type_groups(model, "actuator")
    assert _lists(groups.values()) == [[2], [4], [0, 3, 6], [7], [1, 5]]
    assert sorted(np.concatenate(list(groups.values())).tolist()) == list(range(model.nu))
    for key, indices in groups.items():
        joint_ids = model.actuator_trnid[indices, 0]
        for field, expected in zip(
            ("actuator_biastype", "actuator_gaintype", "actuator_dyntype", "actuator_trntype"), key[:4], strict=True
        ):
            assert np.all(getattr(model, field)[indices] == expected)
        assert np.all(model.jnt_type[joint_ids] == key[4])
        assert np.all(model.actuator_actnum[indices] == key[6])
        qwidth = np.array([7 if kind == 0 else 4 if kind == 1 else 1 for kind in model.jnt_type[joint_ids]])
        vwidth = np.array([np.sum(model.dof_jntid == joint) for joint in joint_ids])
        assert np.all(qwidth == qwidth[0])
        assert np.all(vwidth == vwidth[0])
    active = np.concatenate([indices for indices in groups.values() if np.any(model.actuator_actnum[indices])])
    np.testing.assert_array_equal(active, [1, 5])
    np.testing.assert_array_equal(model.actuator_actadr[active], [0, 1])


def test_other_type_groups_and_site_transmissions():
    model = _model("""
    <mujoco><worldbody>
      <site name="ref"/>
      <camera name="fixed"/>
      <body name="moving"><joint name="joint"/><geom size=".1"/>
        <site name="tip"/><camera mode="trackcom"/>
      </body>
    </worldbody>
    <actuator><general site="tip"/><general site="tip" refsite="ref"/></actuator>
    <sensor><jointpos joint="joint"/><jointvel joint="joint"/><jointpos joint="joint"/></sensor>
    <tendon><fixed><joint joint="joint" coef="1"/></fixed>
      <spatial><site site="ref"/><site site="tip"/></spatial></tendon>
    </mujoco>""")
    for kind, field in [("sensor", "sensor_type"), ("wrap", "wrap_type")]:
        grouped = tree.type_groups(model, kind)
        for key, indices in grouped.items():
            np.testing.assert_array_equal(indices, np.flatnonzero(getattr(model, field) == key))
    assert len(tree.type_groups(model, "actuator")) == 2
    assert all(key[4] == -1 for key in tree.type_groups(model, "actuator"))
    assert len(tree.type_groups(model, "camera")) == 2


def test_tables_cached_and_readonly():
    model = _model(_MULTI_DOF_XML)
    for function in (tree.body_levels, tree.dof_levels, tree.body_groups):
        first = function(model)
        with mock.patch.object(tree, "_levels", side_effect=AssertionError("rebuilt")):
            assert function(model) is first
    first = tree.type_groups(model, "joint")
    with mock.patch.object(tree, "_group", side_effect=AssertionError("rebuilt")):
        assert tree.type_groups(model, "j") is first
        assert tree.body_groups(model) is tree.body_groups(model)
    arrays = [
        *tree.body_levels(model),
        *tree.dof_levels(model),
        *first.values(),
        *(indices for level in tree.body_groups(model) for indices in level.values()),
    ]
    for array in arrays:
        assert type(array) is np.ndarray
        assert array.dtype.kind in "iu"
        assert not array.flags.writeable
    assert tree.body_levels(_model(_MULTI_DOF_XML)) is not tree.body_levels(model)


def test_world_only_and_empty_groups():
    model = _model("<mujoco><worldbody/></mujoco>")
    assert _lists(tree.body_levels(model)) == [[0]]
    assert tree.dof_levels(model) == ()
    assert tree.body_groups(model)[0][()].tolist() == [0]
    for kind in ("joint", "actuator", "sensor", "wrap", "camera"):
        assert tree.type_groups(model, kind) == {}

    def world(bodies, carry):
        assert carry is None
        return np.ones((len(bodies), 7), dtype=np.float32)

    np.testing.assert_array_equal(scan.sweep_down(model, world), np.ones((1, 7)))
    np.testing.assert_array_equal(scan.sweep_up(model, world), np.ones((1, 7)))


def test_unbalanced_tree_and_shared_parent():
    model = _model("""<mujoco><worldbody>
      <body><body><body/></body><body/></body><body/>
    </worldbody></mujoco>""")
    assert _lists(tree.body_levels(model)) == [[0], [1, 5], [2, 4], [3]]
    local = np.arange(1, 7, dtype=np.int64)

    def callback(bodies, carry):
        return local[bodies] + (0 if carry is None else carry)

    np.testing.assert_array_equal(scan.sweep_down(model, callback), [1, 3, 6, 10, 8, 7])
    np.testing.assert_array_equal(scan.sweep_up(model, callback), [21, 14, 7, 4, 5, 6])


def test_invalid_kind_and_callback_shape():
    model = _model(_MULTI_DOF_XML)
    with pytest.raises(ValueError, match="Unknown grouping kind"):
        tree.type_groups(model, "unknown")
    with pytest.raises(ValueError, match="one value per body"):
        scan.sweep_down(model, lambda bodies, carry: np.zeros(len(bodies) + 1))
