# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth_test.py (MuJoCo 4.1.0).
# Changes: compare batched tendons to C. batched comparisons against C.
"""Fixed and spatial tendon checks against MuJoCo 4.1.0 C, then the kernel against the reference.

The reference part covers the public models, chains of moving cylinders with contact patterns varying across
environments, spool lengths and dense moments across winding and idler contact regimes, two single-guide tendons
sharing mj_tendon's path table before the writeback, and the public per-pose tendon paths against independently
staged MuJoCo data.

The kernel part covers the simulator and the compiled program on the same models, the spool cases, a grazing
sphere told apart from a crossing or a clear segment, single-wrap boundaries, and the public tendon launch with a
replay of its physical output ports.
"""

from copy import copy
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.tendons.tendon import reference as tendon
from neuron_sim.rigid.tendons.tendon import reference as numpy_ref
from neuron_sim.rigid.tendons.tendon import static as contract
from neuron_sim.rigid.tendons.tendon import static as tendon_static
from neuron_sim.rigid.tendons.tendon.static import (
    BINDING,
    KERNEL_WRITES,
    MECHANICS_WRITES,
    PATH_WRITES,
    STAGES,
    geom_indices,
    indices,
    spool_indices,
)
from neuron_sim.rigid.tendons.tendon_path_slice.reference import tendon_path_slice
from neuron_sim.rigid.tendons.tendon_wrap import reference as _tendon_wrap
from neuron_sim.runtime import launcher, loader
from tests.constraint.core.test_efc_jac import compile_program
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing


def _check(mjm, nenv, dtype, *, resting=False, qpos=None):
    sources = testing.states(mjm, nenv, seed=411)
    rng = np.random.default_rng(902)
    for index, source in enumerate(sources):
        if qpos is not None:
            source.qpos[:] = qpos[index]
        elif resting:
            mujoco.mj_resetData(mjm, source)
        else:
            mujoco.mj_integratePos(mjm, source.qpos, rng.normal(size=mjm.nv), 0.4)
        mujoco.mj_kinematics(mjm, source)
        mujoco.mj_comPos(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype) if sources else loader.make_data(model, nenv, dtype)
    data.ten_length.fill(np.nan)
    data.ten_J.fill(np.nan)
    snapshot = {field.name: getattr(data, field.name).copy() for field in fields(data)
                if field.name not in ("nenv", "dtype")}
    output = launcher.run_segment(model, data, "tendon", device="reference")
    assert output is not data
    assert output.ten_length.shape == (nenv, mjm.ntendon)
    assert output.ten_J.shape == (nenv, mjm.ntendon, mjm.nv)
    assert output.ten_length.dtype == output.ten_J.dtype == dtype
    for name, value in snapshot.items():
        np.testing.assert_array_equal(getattr(data, name), value, err_msg=name)
        if name not in tendon.BINDING.writes:
            assert getattr(output, name) is getattr(data, name)
    lengths, moments = [], []
    for source in sources:
        mujoco.mj_tendon(mjm, source)
        dense = np.zeros((mjm.ntendon, mjm.nv))
        mujoco.mju_sparse2dense(dense, source.ten_J, mjm.ten_J_rownnz, mjm.ten_J_rowadr, mjm.ten_J_colind)
        lengths.append(source.ten_length.copy())
        moments.append(dense)
    want = {"ten_length": np.asarray(lengths).reshape(nenv, mjm.ntendon),
            "ten_J": np.asarray(moments).reshape(nenv, mjm.ntendon, mjm.nv)}
    testing.assert_fields({name: getattr(output, name) for name in want}, want, "tendon", dtype=dtype)
    tables = indices(model)
    assert indices(model) is tables
    for table in tables[0] + tables[1]:
        assert not table.flags.writeable
        assert table.dtype == (np.dtype(dtype) if table.dtype.kind == "f" else np.dtype(np.int32))
    mask = tendon_static.site_dof_mask(model)
    assert tendon_static.site_dof_mask(model) is mask
    assert mask.shape == (tables[1][0].size, mjm.nv)
    assert mask.dtype == np.dtype(bool)
    assert not mask.flags.writeable
    return output


@pytest.mark.parametrize("filename", ["fixed", "fixed_site", "site", "pulley_site", "no_tendon",
                                      "fixed_site_wrap", "pulley_fixed_site_wrap", "pulley_site_wrap",
                                      "pulley_wrap", "site_wrap", "tendon", "wrap_sidesite"])
@pytest.mark.parametrize("nenv", [1, 4])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_public_models(filename, nenv, dtype):
    _check(testing.model(f"tendon/{filename}.xml"), nenv, dtype)


@pytest.mark.parametrize("gap", [0, 1e-16, 1e-15, 1e-14])
@pytest.mark.parametrize("nenv", [1, 4])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_coincident_different_bodies(gap, nenv, dtype):
    mjm = mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody>
      <body><joint type="slide" axis="1 0 0"/><geom size=".1"/><site name="a"/></body>
      <body pos="0 {gap} 0"><joint type="slide" axis="0 1 0"/>
        <geom size=".1"/><site name="b"/></body>
    </worldbody><tendon><spatial><site site="a"/><site site="b"/></spatial></tendon></mujoco>
    """)
    output = _check(mjm, nenv, dtype, resting=True)
    if gap < mujoco.mjMINVAL:
        np.testing.assert_array_equal(output.ten_J[:, 0], np.tile([-1, 0], (nenv, 1)))


@pytest.mark.parametrize("nenv", [0, 7, 129])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_environment_boundaries(nenv, dtype):
    _check(testing.model("tendon/pulley_site.xml"), nenv, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_same_body_and_world_only(dtype):
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><site name="a"/><site name="b" pos="1 2 3"/></worldbody>
    <tendon><spatial><site site="a"/><site site="b"/><site site="a"/></spatial></tendon></mujoco>
    """)
    _check(mjm, 4, dtype, resting=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_signed_fixed_and_moving_same_body(dtype):
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body pos="0 0 1">
      <joint name="hinge" axis="1 2 3" range="-30 60" ref="10"/>
      <joint name="slide" type="slide" axis="1 0 0" range="-.2 .3" ref=".1"/>
      <geom size=".1"/><site name="a"/><site name="b" pos=".2 .3 .4"/>
    </body></worldbody><tendon>
      <fixed><joint joint="hinge" coef="-2"/><joint joint="slide" coef=".5"/></fixed>
      <spatial><site site="a"/><site site="b"/><site site="a"/></spatial>
      <fixed><joint joint="slide" coef="-3"/><joint joint="hinge" coef="0"/></fixed>
    </tendon></mujoco>
    """)
    output = _check(mjm, 4, dtype)
    np.testing.assert_array_equal(output.ten_J[:, 1], np.zeros((4, mjm.nv), dtype=dtype))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_pulley_divisor_resets_between_tendons(dtype):
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><site name="a"/><body pos="1 0 0">
      <joint type="slide" axis="1 0 0"/><geom size=".1"/><site name="b"/>
    </body></worldbody><tendon>
      <spatial><pulley divisor="4"/><site site="a"/><site site="b"/></spatial>
      <spatial><site site="a"/><site site="b"/></spatial>
    </tendon></mujoco>
    """)
    _check(mjm, 4, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_tiny_pulley_divisor(dtype):
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><site name="a"/><body pos="1 0 0">
      <joint type="slide" axis="1 0 0"/><geom size=".1"/><site name="b"/>
    </body><body pos="0 1 0">
      <joint type="slide" axis="0 1 0"/><geom size=".1"/><site name="c"/>
    </body></worldbody><tendon><spatial>
      <pulley divisor="1e-16"/><site site="a"/><site site="b"/>
      <pulley divisor="3"/><site site="a"/><site site="c"/>
    </spatial></tendon></mujoco>
    """)
    _check(mjm, 4, dtype, resting=True)


def test_radial_site_with_pulley():
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><site name="pivot"/><body>
      <joint axis="1 2 3"/><geom size=".1"/><site name="tip" pos=".4 -.7 .3"/>
    </body></worldbody><tendon><spatial><pulley divisor="1e-12"/>
      <site site="pivot"/><site site="tip"/></spatial></tendon></mujoco>
    """)
    _check(mjm, 4, np.float64)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("gap,divisor", [(1e-25, 1e-25), (1e20, 1)])
def test_site_distance_dynamic_range(dtype, gap, divisor):
    mjm = mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody><site name="a"/><body pos="0 {gap} 0"><joint type="slide" axis="0 1 0"/>
      <geom size=".1"/><site name="b"/>
    </body></worldbody><tendon><spatial><pulley divisor="{divisor}"/>
      <site site="a"/><site site="b"/></spatial></tendon></mujoco>
    """)
    _check(mjm, 4, dtype, resting=True)


def test_zero_turn_spool():
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><site name="b" pos="1 0 0"/>
      <body><joint/><site name="a" pos=".2 0 0"/>
        <geom name="wrap" type="cylinder" size=".2 .3"/></body>
    </worldbody><tendon><spatial><site site="a"/><geom geom="wrap" turns="0"/><site site="b"/></spatial></tendon></mujoco>
    """)
    _check(mjm, 1, np.float64, resting=True)


def test_shared_binding():
    assert tendon.BINDING is tendon_static.BINDING
    assert tendon.BINDING.segment == "tendon"
    assert tendon.BINDING.reads == ("qpos", "site_xpos", "geom_xpos", "geom_xmat", "xaxis", "subtree_com", "cdof")
    assert tendon.BINDING.writes == ("ten_length", "ten_J", "ten_wrapadr", "ten_wrapnum", "wrap_obj", "wrap_xpos")


@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("jacobian", ["dense", "sparse"])
def test_common_ancestor_dofs(nenv, dtype, jacobian):
    mjm = mujoco.MjModel.from_xml_string(f"""
    <mujoco><option jacobian="{jacobian}"/><worldbody>
      <body pos=".3 -.4 1"><freejoint/><geom size=".1"/>
        <site name="a" pos=".2 -.3 .1"/>
        <body pos=".4 .2 -.1"><geom size=".1"/><site name="b" pos=".1 -.2 .3"/></body>
        <body pos="-.2 .1 .4"><joint name="hinge" axis="1 2 3"/>
          <geom size=".1"/><site name="c" pos=".3 .1 -.2"/>
          <body pos=".2 -.3 .1"><joint name="slide" type="slide" axis="2 3 1"/>
            <geom size=".1"/><site name="d" pos="-.1 .2 .4"/>
          </body>
        </body>
      </body>
    </worldbody><tendon>
      <spatial><pulley divisor="1e-8"/><site site="a"/><site site="b"/></spatial>
      <spatial><site site="b"/><site site="c"/><site site="d"/>
        <pulley divisor="2"/><site site="a"/><site site="d"/></spatial>
      <fixed><joint joint="hinge" coef="-.3"/><joint joint="slide" coef="2"/></fixed>
    </tendon></mujoco>
    """)
    output = _check(mjm, nenv, dtype)
    np.testing.assert_array_equal(output.ten_J[:, :2, :6], np.zeros((nenv, 2, 6), dtype=dtype))


_SLIDE = """
      <mujoco>
        <worldbody>
          <site name="p0" pos="-1 .05 0"/>
          <geom name="c1" type="cylinder" size=".2 .1"/>
          <site name="s1" pos="0 1 0"/>
          <body pos="1 0 0">
            <joint name="slide" type="slide" axis="0 1 0"/>
            <geom name="c2" type="cylinder" size=".2 .1"/>
            <site name="s2" pos="0 1 0"/>
          </body>
          <site name="p1" pos="2 .05 0"/>
        </worldbody>
        <tendon>
          <spatial>
            <site site="p0"/>
            <geom geom="c1" sidesite="s1"/>
            <geom geom="c2" sidesite="s2"/>
            <site site="p1"/>
          </spatial>
        </tendon>
      </mujoco>
    """

_IDLERS = """
      <mujoco>
        <worldbody>
          <site name="p0" pos=".2 .05 0"/>
          <geom name="idler1" type="cylinder" pos="1 0 0" size=".15 .05"/>
          <site name="s1" pos="1 1 0"/>
          <body name="link2" pos="1 0 0">
            <joint name="elbow" axis="0 0 1"/>
            <geom name="idler2" type="cylinder" pos=".45 0 0" size=".15 .05"/>
            <site name="s2" pos=".45 1 0"/>
            <site name="p1" pos=".9 -.1 0"/>
          </body>
        </worldbody>
        <tendon>
          <spatial>
            <site site="p0"/>
            <geom geom="idler1" sidesite="s1"/>
            <geom geom="idler2" sidesite="s2"/>
            <site site="p1"/>
          </spatial>
        </tendon>
      </mujoco>
    """

_MOVING = """
      <mujoco>
        <worldbody>
          <body quat="1 .3 -.2 .4">
            <site name="p0" pos="-.5 .1 .2"/>
            <body>
              <joint name="h1" axis="0 0 1"/>
              <geom name="g1" type="cylinder" pos=".5 0 0" size=".15 .1"/>
              <site name="s1" pos=".5 1 0"/>
              <body pos="1 0 0">
                <joint name="h2" axis="0 0 1"/>
                <joint name="sl" type="slide" axis="0 1 0"/>
                <geom name="g2" type="cylinder" size=".2 .1"/>
                <site name="s2" pos="0 -1 0"/>
                <body pos=".8 0 0">
                  <joint name="sz" type="slide" axis="0 0 1"/>
                  <geom name="g3" type="cylinder" size=".1 .1"/>
                  <site name="s3" pos="0 1 0"/>
                  <site name="p1" pos=".5 0 -.3"/>
                </body>
              </body>
            </body>
          </body>
        </worldbody>
        <tendon>
          <spatial>
            <site site="p0"/>
            <geom geom="g1" sidesite="s1"/>
            <geom geom="g2" sidesite="s2"/>
            <geom geom="g3" sidesite="s3"/>
            <site site="p1"/>
          </spatial>
          <spatial>
            <site site="p0"/>
            <geom geom="g1" sidesite="s1"/>
            <geom geom="g2" sidesite="s2"/>
            <site site="p1"/>
            <pulley divisor="2"/>
            <site site="p0"/>
            <geom geom="g3" sidesite="s3"/>
            <site site="p1"/>
            <site site="p0"/>
          </spatial>
        </tendon>
      </mujoco>
    """

_CHAIN_OUT_OF_ORDER_XML = """
<mujoco>
  <option>
    <flag gravity="disable" contact="disable"/>
  </option>
  <worldbody>
    <body name="frame" pos="0.131747 0.533146 0.264571"
          quat="-0.770477 0.247464 -0.222424 -0.543740">
      <freejoint name="root"/>
      <geom type="sphere" size=".01" mass="1"/>
      <body name="b0" pos="0.512794 -0.112931 0">
        <joint name="x0" type="slide" axis="1 0 0"/>
        <joint name="y0" type="slide" axis="0 1 0"/>
        <geom name="g0" type="cylinder" size="0.063056 .05" mass=".1"/>
        <site name="side0" pos="0.089217 -0.072144 0"/>
      </body>
      <body name="b1" pos="0.939215 -0.189728 0">
        <joint name="x1" type="slide" axis="1 0 0"/>
        <joint name="y1" type="slide" axis="0 1 0"/>
        <geom name="g1" type="cylinder" size="0.075788 .05" mass=".1"/>
        <site name="side1" pos="-0.073000 0.104690 0"/>
      </body>
      <body name="ob" pos="-0.612987 -0.097088 0">
        <joint name="ox" type="slide" axis="1 0 0"/>
        <joint name="oy" type="slide" axis="0 1 0"/>
        <geom type="sphere" size=".01" mass=".1"/>
        <site name="origin"/>
      </body>
      <body name="ib" pos="1.267398 -0.005036 0">
        <joint name="ix" type="slide" axis="1 0 0"/>
        <joint name="iy" type="slide" axis="0 1 0"/>
        <geom type="sphere" size=".01" mass=".1"/>
        <site name="insertion"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="t">
      <site site="origin"/>
      <geom geom="g0" sidesite="side0"/>
      <geom geom="g1" sidesite="side1"/>
      <site site="insertion"/>
    </spatial>
  </tendon>
  <keyframe>
    <key qpos="0.864391 0.371005 -0.759842 0.024081 0.525930 -0.383882 0.758585
               0.364836 0.285669 -0.326605 0.400209 0.300055 0.509420 0.111499
               0.010231"/>
  </keyframe>
</mujoco>
"""


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [0, 3, 7, 129])
def test_tendon_chain_slide(dtype, nenv):
    model = mujoco.MjModel.from_xml_string(_SLIDE)
    positions = np.resize([0., .4, -.5], nenv)
    _check(model, nenv, dtype, qpos=positions)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_tendon_chain_idlers(dtype):
    model = mujoco.MjModel.from_xml_string(_IDLERS)
    positions = np.deg2rad([-80, -60, -30, 0, 5, 7, 8, 10, 30, 50, 56, 58, 70, 80])
    _check(model, len(positions), dtype, qpos=positions)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_tendon_chain_out_of_order(dtype):
    model = mujoco.MjModel.from_xml_string(_CHAIN_OUT_OF_ORDER_XML)
    _check(model, 1, dtype, qpos=model.key_qpos)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_tendon_chain_moving(dtype):
    model = mujoco.MjModel.from_xml_string(_MOVING)
    positions = np.random.default_rng(0).uniform(-.4, .4, (8, model.nq))
    _check(model, len(positions), dtype, qpos=positions)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('spacing', [0., .25, .4])
def test_pinched_cylinders_after_pulley(dtype, spacing):
    xml = (_SLIDE.replace('<body pos="1 0 0">', f'<body pos="{spacing} 0 0">')
           .replace('name="s2" pos="0 1 0"', 'name="s2" pos="0 -1 0"')
           .replace('<spatial>', '<spatial><pulley divisor="3"/>'))
    model = mujoco.MjModel.from_xml_string(xml)
    _check(model, 3, dtype, qpos=[0., .4, -.5])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_zero_planar_length(dtype):
    model = mujoco.MjModel.from_xml_string(_SLIDE.replace('pos="2 .05 0"', 'pos="-1 .05 1"')
                                           .replace('pos="-1 .05', 'pos="0 .05'))
    _check(model, 3, dtype, qpos=[0., .4, -.5])


_SPOOL_XML = """
<mujoco>
  <worldbody>
    <geom name="post" type="cylinder" size=".03 .1" pos=".6 1 .1" zaxis="0 1 0"/>
    <site name="side" pos=".6 1 .3"/>
    <site name="end" pos=".9 1 .1"/>
    <site name="fixed" pos="-.3 0 -.1"/>
    <body name="drum0">
      <joint axis="0 1 0"/>
      <geom name="drum0" type="cylinder" size=".04 .03" zaxis="0 1 0"/>
      <site name="anchor0" pos="0 0 .04"/>
      <site name="anchor3" pos="0 .01 -.04"/>
    </body>
    <body name="drum1" pos="0 1 0">
      <joint axis="0 -1 0"/>
      <geom name="drum1" type="cylinder" size=".04 .03" pos=".01 0 .005"
        zaxis="0 1 0"/>
      <site name="anchor1" pos=".01 0 .045"/>
    </body>
    <body name="drum2" pos="0 2 0">
      <joint axis="0 1 0"/>
      <geom name="drum2" type="cylinder" size=".04 .03" zaxis="0 1 0"/>
      <site name="anchor2" pos=".02 .01 .06"/>
    </body>
    <body pos=".3 0 .1">
      <joint type="slide" axis="1 0 0"/>
      <joint type="slide" axis="0 1 0"/>
      <joint type="slide" axis="0 0 1"/>
      <geom size=".02"/>
      <site name="load0"/>
    </body>
    <body pos=".3 1 .1">
      <joint type="slide" axis="1 0 0"/>
      <joint type="slide" axis="0 0 1"/>
      <geom size=".02"/>
      <site name="load1"/>
    </body>
    <body pos=".3 2 .1">
      <joint type="slide" axis="0 1 0"/>
      <geom size=".02"/>
      <site name="load2"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="rope0">
      <site site="anchor0"/>
      <geom geom="drum0" turns="0"/>
      <site site="load0"/>
    </spatial>
    <spatial name="wrap">
      <site site="load1"/>
      <geom geom="post" sidesite="side"/>
      <site site="end"/>
    </spatial>
    <spatial name="rope1">
      <site site="anchor1"/>
      <geom geom="drum1" turns="2"/>
      <site site="load1"/>
      <geom geom="post" sidesite="side"/>
      <site site="end"/>
    </spatial>
    <spatial name="rope2">
      <site site="anchor2"/>
      <geom geom="drum2" turns="-3"/>
      <site site="load2"/>
    </spatial>
    <spatial name="rope3">
      <site site="anchor3"/>
      <geom geom="drum0" turns="-1.5"/>
      <site site="fixed"/>
    </spatial>
  </tendon>
</mujoco>
"""


_SPOOL_QPOS = np.array([
    [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 3.0, -4.0, 0.05, 0.02, -0.03, 0.04, 0.02, 0.03],
    [2.2, -5.0, 6.0, -0.04, -0.03, 0.05, -0.05, 0.04, -0.02],
    [5.0, -13.8, 19.8, 0.03, 0.01, 0.02, 0.02, -0.03, 0.01],
    [-5.0, -20.0, 26.0, -0.02, 0.03, -0.04, 0.03, 0.05, -0.03],
    [30.0, 25.0, -25.0, 0.05, -0.02, 0.04, -0.04, -0.02, 0.02],
    [-30.0, -30.0, 35.0, 0.01, 0.04, -0.01, 0.05, 0.01, -0.01],
    [12.0, 8.0, 15.0, -0.05, -0.01, 0.03, -0.02, 0.03, 0.03],
    [7.5, 1.0, 3.0, 0.02, 0.02, -0.05, 0.01, -0.05, -0.02],
])


_SPOOL_IDLER_XML = """
<mujoco>
  <worldbody>
    <body name="housing">
      <freejoint/>
      <geom type="box" size=".05 .02 .05" pos="0 .1 0"/>
      <body name="drum">
        <joint name="drum" axis="0 1 0"/>
        <geom name="drum" type="cylinder" size=".04 .03" zaxis="0 1 0"/>
        <site name="anchor0" pos="0 0 .04"/>
        <site name="anchor1" pos=".02 0 .06"/>
      </body>
      <body name="idler1" pos=".15 0 .08">
        <joint name="idler1" type="slide" axis="0 0 1"/>
        <geom name="idler1" type="cylinder" size=".02 .02" zaxis="0 1 0"/>
        <site name="side1" pos="0 0 .03"/>
      </body>
      <geom name="idler2" type="cylinder" size=".015 .02" pos=".24 0 .12"
        zaxis="0 1 0"/>
      <site name="side2" pos=".24 0 .16"/>
    </body>
    <body name="load" pos=".3 0 .05">
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="y" type="slide" axis="0 1 0"/>
      <joint name="z" type="slide" axis="0 0 1"/>
      <geom size=".02"/>
      <site name="load"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="rope0">
      <site site="anchor0"/>
      <geom geom="drum" turns="2"/>
      <geom geom="idler1" sidesite="side1"/>
      <geom geom="idler2" sidesite="side2"/>
      <site site="load"/>
    </spatial>
    <spatial name="rope1">
      <site site="anchor1"/>
      <geom geom="drum" turns="-1"/>
      <geom geom="idler1" sidesite="side1"/>
      <geom geom="idler2" sidesite="side2"/>
      <site site="load"/>
    </spatial>
  </tendon>
</mujoco>
"""


def _spool_idler_qpos(n: int) -> np.ndarray:
  """Configurations of the spool and idler model over many turns of the drum."""
  qpos = []
  for t in np.linspace(0, 1, n):
    axis = np.array([np.sin(5 * t), 1.0, np.cos(3 * t)])
    angle = 0.3 * np.sin(7 * t)
    quat = np.zeros(4)
    mujoco.mju_axisAngle2Quat(quat, axis / np.linalg.norm(axis), angle)
    qpos.append(np.concatenate([
        0.05 * np.sin([2 * t, 3 * t, 4 * t]),
        quat,
        [
            26 * np.sin(2 * np.pi * 1.3 * t),
            0.02 * np.sin(17 * t),
            0.05 * np.sin(13 * t),
            0.03 * np.sin(9 * t),
            0.2 * np.sin(23 * t),
        ],
    ]))
  return np.array(qpos)


_PINCH = """
      <mujoco>
        <worldbody>
          <body name="drum">
            <joint name="drum" axis="0 1 0"/>
            <geom name="drum" type="cylinder" size=".04 .03" zaxis="0 1 0"/>
            <site name="anchor" pos="0 0 .02"/>
          </body>
          <geom name="idler1" type="cylinder" size=".02 .02" pos=".15 0 .06"
            zaxis="0 1 0"/>
          <site name="side1" pos=".15 0 .10"/>
          <body name="idler2" pos=".19 0 .06">
            <joint name="slide" type="slide" axis="1 0 0"/>
            <geom name="idler2" type="cylinder" size=".02 .02" zaxis="0 1 0"/>
            <site name="side2" pos="0 0 -.04"/>
          </body>
          <body name="load" pos=".32 0 .12">
            <joint name="z" type="slide" axis="0 0 1"/>
            <geom size=".02"/>
            <site name="load"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="rope">
            <site site="anchor"/>
            <geom geom="drum" turns="2"/>
            <geom geom="idler1" sidesite="side1"/>
            <geom geom="idler2" sidesite="side2"/>
            <site site="load"/>
          </spatial>
        </tendon>
      </mujoco>
    """


_INSIDE = """
      <mujoco>
        <worldbody>
          <body name="drum">
            <joint name="drum" type="hinge" axis="0 0 1"/>
            <geom name="drum" type="cylinder" size=".1 .05"/>
            <site name="anchor" pos=".1 0 0"/>
          </body>
          <geom name="idler" type="cylinder" pos=".3 .2 0" size=".05 .05"/>
          <site name="side" pos=".3 .28 0"/>
          <body name="end" pos=".5 0 0">
            <joint name="sx" type="slide" axis="1 0 0"/>
            <joint name="sy" type="slide" axis="0 1 0"/>
            <joint name="sz" type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".01" contype="0" conaffinity="0"/>
            <site name="end"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="rope">
            <site site="anchor"/>
            <geom geom="drum" turns="2"/>
            <geom geom="idler" sidesite="side"/>
            <site site="end"/>
          </spatial>
          <spatial name="direct">
            <site site="anchor"/>
            <geom geom="drum" turns="2"/>
            <site site="end"/>
          </spatial>
        </tendon>
      </mujoco>
    """


_UTURN = """
      <mujoco>
        <worldbody>
          <body name="drum">
            <joint name="drum" type="hinge" axis="0 0 1"/>
            <geom name="drum" type="cylinder" size=".1 .05"/>
            <site name="anchor" pos=".1 0 0"/>
          </body>
          <geom name="idler1" type="cylinder" pos=".25 .12 0" size=".04 .05"/>
          <site name="side1" pos=".30 .20 0"/>
          <geom name="idler2" type="cylinder" pos=".25 -.12 0" size=".04 .05"/>
          <site name="side2" pos=".30 -.20 0"/>
          <body name="end" pos=".04 0 .1">
            <joint name="sx" type="slide" axis="1 0 0"/>
            <joint name="sy" type="slide" axis="0 1 0"/>
            <joint name="sz" type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".01" contype="0" conaffinity="0"/>
            <site name="end"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="rope">
            <site site="anchor"/>
            <geom geom="drum" turns="2"/>
            <geom geom="idler1" sidesite="side1"/>
            <geom geom="idler2" sidesite="side2"/>
            <site site="end"/>
          </spatial>
        </tendon>
      </mujoco>
    """


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_tendon_spool(dtype):
    model = mujoco.MjModel.from_xml_string(_SPOOL_XML)
    output = _check(model, len(_SPOOL_QPOS), dtype, qpos=_SPOOL_QPOS)
    assert np.all(output.ten_length[[5, 6], 0] > 4 * 2 * np.pi * .04)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_tendon_spool_idler(dtype):
    model = mujoco.MjModel.from_xml_string(_SPOOL_IDLER_XML)
    positions = _spool_idler_qpos(400)
    for batch in np.array_split(positions, 8):
        _check(model, len(batch), dtype, qpos=batch)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_tendon_spool_idler_pinch(dtype):
    positions = [[0, 0, 0], [0, -.01, 0], [-12.5, -.01, 0], [0, .05, 0]]
    _check(mujoco.MjModel.from_xml_string(_PINCH), len(positions), dtype, qpos=positions)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_tendon_spool_idler_end_inside_drum(dtype):
    positions = [[0, 0, 0, 0], [0, -.35, 0, 0], [0, -.45, 0, 0], [0, -.47, .04, 0],
                 [.7, -.45, .02, 0], [0, -.45, 0, .2], [0, -.5, 0, 0]]
    _check(mujoco.MjModel.from_xml_string(_INSIDE), len(positions), dtype, qpos=positions)
    _check(mujoco.MjModel.from_xml_string(_UTURN), 1, dtype, resting=True)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('turns', [-.5, .5])
def test_half_turn_branch(dtype, turns):
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><site name="end" pos="1 0 .2"/>
      <body><joint/><geom name="drum" type="cylinder" size=".1 .1"/>
        <site name="anchor" pos=".1 0 0"/></body></worldbody>
      <tendon><spatial><site site="anchor"/><geom geom="drum" turns="0"/>
        <site site="end"/></spatial></tendon></mujoco>""")
    model.wrap_prm[1] = turns * 2 * np.pi
    _check(model, 1, dtype, resting=True)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_empty_spool_batch(dtype):
    _check(mujoco.MjModel.from_xml_string(_SPOOL_IDLER_XML), 0, dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_paid_out_collinear_guide(dtype):
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><site name="end" pos="0 .5 0"/>
      <geom name="idler" type="cylinder" size=".015 .05" pos=".125 .125 0"/>
      <site name="side" pos=".125 .25 0"/>
      <body><joint/><geom name="drum" type="cylinder" size=".025 .05"/>
        <site name="anchor" pos=".25 .25 0"/></body></worldbody>
      <tendon><spatial><site site="anchor"/><geom geom="drum" turns="0"/>
        <geom geom="idler" sidesite="side"/><site site="end"/></spatial></tendon></mujoco>""")
    _check(model, 1, dtype, resting=True)


def offset_frames(kind):
    """Return one model and independent C records before and after the guide clears."""
    model = mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody>
      <body><joint type="slide" axis="0 1 0"/><geom name="guide" type="{kind}" size=".5 1"/></body>
      <geom name="other" pos="0 3 0" size=".5"/>
      <site name="left" pos="-1 .25 0"/><site name="right" pos="1 .25 0"/>
      <site name="start" pos="-2 3.25 0"/><site name="end" pos="1 3.25 0"/>
    </worldbody><tendon>
      <spatial><site site="left"/><geom geom="guide"/><site site="right"/></spatial>
      <spatial><site site="start"/><geom geom="other"/><site site="end"/></spatial>
    </tendon></mujoco>""")
    frames = []
    for displacement in (0, -1):
        frame = mujoco.MjData(model)
        frame.qpos[0] = displacement
        mujoco.mj_forward(model, frame)
        frames.append(frame)
    return model, frames


def c_path(frame, tendon_id, *, addresses=None):
    """Read one valid C path; override only addresses for the stale-frame control."""
    starts = frame.ten_wrapadr if addresses is None else addresses
    return tendon_path_slice(starts[None], frame.ten_wrapnum[None], frame.wrap_obj[None],
                             frame.wrap_xpos[None], 0, tendon_id)


def reference_paths(model, data):
    """Yield frame, tendon, and ordered path for each site–single guide–site span."""
    tendons, starts, ends, geoms, sides, spheres, *_ = geom_indices(model)
    start, end = data.site_xpos[:, starts], data.site_xpos[:, ends]
    arc, entry, exit_point = _tendon_wrap.wrap(
        start, end, data.geom_xpos[:, geoms], data.geom_xmat[:, geoms], model.geom_size[geoms, 0],
        data.site_xpos[:, np.maximum(sides, 0)], sides >= 0, spheres)
    for env in range(data.nenv):
        for span, tendon_id in enumerate(tendons):
            index = env, span
            objects, points = [-1], [start[index]]
            if arc[index] >= 0:
                objects.extend([geoms[span], geoms[span]])
                points.extend([entry[index], exit_point[index]])
            yield env, tendon_id, (np.array([*objects, -1]), np.stack([*points, end[index]]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["sphere", "cylinder"])
def test_second_path_moves(kind, dtype):
    mjm, frames = offset_frames(kind)
    old, new = frames
    np.testing.assert_array_equal([old.ten_wrapnum, new.ten_wrapnum], [[4, 4], [2, 4]])
    assert old.ten_wrapadr[1] - new.ten_wrapadr[1] == 2

    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, frames, model, dtype=dtype)
    lengths = tendon.run(model, data).ten_length
    testing.assert_fields({"ten_length": lengths}, {"ten_length": [frame.ten_length for frame in frames]},
                          "tendon", dtype=dtype)
    checked = set()
    for env, tendon_id, (obj, xpos) in reference_paths(model, data):
        frame = frames[env]
        ref_obj, ref_xpos = c_path(frame, tendon_id)
        assert len(obj) == len(ref_obj) == frame.ten_wrapnum[tendon_id]
        np.testing.assert_array_equal(obj, ref_obj)
        testing.assert_fields({"ten_length": xpos}, {"ten_length": ref_xpos}, "tendon", dtype=dtype)
        checked.add((env, tendon_id))
    assert checked == {(0, 0), (0, 1), (1, 0), (1, 1)}

    stale_obj, _ = c_path(new, 1, addresses=old.ten_wrapadr)
    current_obj, _ = c_path(new, 1)
    assert stale_obj[0] == current_obj[2] == mjm.geom("other").id
    assert current_obj[0] == -1


PATH = ("ten_wrapadr", "ten_wrapnum", "wrap_obj", "wrap_xpos")


def _float32_bounds(model, snapshots):
    from tests.support.mujoco_reference.metrics import Tolerances, tangent_allow
    from tests.support.mujoco_reference.segments import TANGENT_Q

    floor, tolerance = Tolerances.load().lookup('tendon', 'wrap_xpos', 'float32')
    return [tolerance * (np.abs(state.wrap_xpos.reshape(-1, 3)) + floor)
            + TANGENT_Q * tangent_allow(model, state)[:, None] for state in snapshots]


def _tendon_path_output_check(model, mjm, states, dtype, previous=None):
    staged = testing.staged(mjm, states, *STAGES)
    current = loader.put_data(mjm, staged, model, dtype)
    for state in staged:
        for name in BINDING.reads:
            value = getattr(state, name)
            value[:] = value.astype(dtype)
    c_model = copy(mjm)
    for name in ("geom_size", "wrap_prm", "qpos0"):
        value = getattr(c_model, name)
        value[:] = value.astype(dtype)
    snapshots = testing.staged(c_model, staged, "mj_tendon")
    reference = loader.put_data(c_model, snapshots, model, np.float64)
    bounds = _float32_bounds(c_model, snapshots) if dtype == np.float32 else None
    if previous is None:
        data = current.replace(**{name: np.full_like(getattr(current, name), -77) for name in PATH})
    else:
        data = previous.replace(**{name: getattr(current, name) for name in BINDING.reads})
    saved = {name: getattr(data, name).copy() for name in PATH}
    result = launcher.run_segment(model, data, "tendon", device="reference")
    got = loader.get_data(model, result)
    for name in PATH:
        np.testing.assert_array_equal(getattr(data, name), saved[name])
        assert got[name].shape == getattr(reference, name).shape
        assert got[name].dtype == (dtype if name == "wrap_xpos" else np.int32)
    fields = ("ten_length", "ten_J", "ten_wrapadr", "ten_wrapnum")
    testing.assert_fields(got, {name: getattr(reference, name) for name in fields}, "tendon", dtype=dtype)
    for env, (starts, counts) in enumerate(zip(reference.ten_wrapadr, reference.ten_wrapnum, strict=True)):
        for start, count in zip(starts, counts, strict=True):
            interval = slice(start, start + count)
            for name, width in (("wrap_obj", 1), ("wrap_xpos", 3)):
                actual = got[name][env].reshape(-1, width)[interval]
                expected = getattr(reference, name)[env].reshape(-1, width)[interval]
                if name == "wrap_xpos" and bounds is not None:
                    np.testing.assert_array_compare(np.less_equal, np.abs(actual - expected), bounds[env][interval],
                                                    err_msg=name, equal_nan=False)
                else:
                    testing.assert_fields({name: actual}, {name: expected}, "tendon", dtype=dtype)
    return result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", ["no_tendon", "fixed", "site", "pulley_site", "pulley_fixed_site_wrap"])
def test_public_paths(dtype, name):
    mjm = testing.model(f"tendon/{name}.xml")
    model = loader.put_model(mjm).cast(dtype)
    states = testing.states(mjm, 3, seed=53)
    first = _tendon_path_output_check(model, mjm, states, dtype)
    second = _tendon_path_output_check(model, mjm, states[::-1], dtype, first)
    if name == "fixed":
        assert not np.any(second.ten_wrapnum)
    if name == "site":
        assert np.any(second.wrap_xpos != first.wrap_xpos)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_following_tendon_moves(dtype):
    mjm, states = offset_frames('cylinder')
    model = loader.put_model(mjm).cast(dtype)
    first = _tendon_path_output_check(model, mjm, states, dtype)
    second = _tendon_path_output_check(model, mjm, states[::-1], dtype, first)
    np.testing.assert_array_equal(first.ten_wrapadr[:, 1], [4, 2])
    np.testing.assert_array_equal(second.ten_wrapadr[:, 1], [2, 4])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_second_obstacle(dtype):
    mjm = mujoco.MjModel.from_xml_string(_SLIDE)
    model = loader.put_model(mjm).cast(dtype)
    states = testing.states(mjm, 3)
    for state, displacement in zip(states, (.4, 0, -.5), strict=True):
        state.qpos[:] = displacement
    first = _tendon_path_output_check(model, mjm, states, dtype)
    second = _tendon_path_output_check(model, mjm, states[1:] + states[:1], dtype, first)
    np.testing.assert_array_equal(second.wrap_obj[0].ravel()[:6],
                                  [-1, mjm.geom("c1").id, mjm.geom("c1").id,
                                   mjm.geom("c2").id, mjm.geom("c2").id, -1])
    assert first.ten_wrapnum[0, 0] == 4 and second.ten_wrapnum[0, 0] == 6


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("xml,positions,counts", [(_SPOOL_XML, _SPOOL_QPOS, {2, 4}),
                                                  (_SPOOL_IDLER_XML, _spool_idler_qpos(7), {4, 6, 8})],
                         ids=["drum", "drum_with_idlers"])
def test_spool_winding(dtype, xml, positions, counts):
    mjm = mujoco.MjModel.from_xml_string(xml)
    model = loader.put_model(mjm).cast(dtype)
    states = testing.states(mjm, len(positions))
    for state, position in zip(states, positions, strict=True):
        state.qpos[:] = position
    result = _tendon_path_output_check(model, mjm, states, dtype)
    assert set(result.ten_wrapnum[:, 0]) == counts
    rewound = _tendon_path_output_check(model, mjm, states[::-1], dtype, result)
    np.testing.assert_array_equal(rewound.ten_wrapnum, result.ten_wrapnum[::-1])


BASE = ('pendula', 'constraints', 'sensor')
MODELS = BASE + tuple(f'tendon/{name}.xml' for name in ('fixed', 'site', 'fixed_site', 'pulley_site', 'no_tendon',
                                                       'site_wrap', 'wrap_sidesite')) + ('actuator/arm26.xml',)


@pytest.mark.simulator
def test_binding():
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    assert tendon.BINDING is contract.BINDING is numpy_ref.BINDING


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 4), (129, 1)])
def test_simulator(name, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    # no_tendon.xml: every tendon output is empty, so nothing launches
    _testing.check_against_reference('tendon', name, nenv, group, 79, launch=name != 'tendon/no_tendon.xml')


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding('tendon', name)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_capacity(name):
    from tests.support import kernel_contract_checks as _testing

    for group in (1, 4):
        assert _testing.check_capacity('tendon', name, group) > 0


@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
def test_compiles(name):
    from tests.support import kernel_contract_checks as _testing

    seconds = _testing.check_compiles('tendon', name)
    assert seconds > 0


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
def test_compiled_values(name, tmp_path):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture('tendon', name, 7, 59)
    kernel = tendon.build(model)
    expected = numpy_ref.run(model, data)
    compiler = compiled_support.fresh()
    neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                         artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size
    physical = dict(zip(kernel.output_names, outputs, strict=True))
    want = {key: getattr(expected, key) for key in kernel.writes}
    compiled = {key: physical[key].reshape((128, *array.shape[1:]))[:7] if array.size else np.empty_like(array)
                for key, array in want.items()}
    with _testing.simulator_only(launch=name != 'tendon/no_tendon.xml'):  # no tendons: empty outputs, no work
        result = kernel.simulate(data)
    for _level, actual in [('L1', {key: getattr(result, key) for key in want}), ('L2', compiled)]:
        _testing.assert_kernel_fields('tendon', name, actual, want)


@pytest.mark.simulator
def test_single_geometry():
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    model = loader.put_model(testing.model('tendon/site_wrap.xml'))
    kernel = tendon.build(model)
    assert kernel.shapes[kernel.input_names.index('geom_xmat')] == (128, 1, model.ngeom, 3, 3)


@pytest.mark.simulator
@pytest.mark.parametrize('wraps,kind', [('<geom geom="one" sidesite="side1"/><geom geom="two" sidesite="side2"/>',
                                         'CYLINDER'), ('<geom geom="one" turns="0"/>', 'SPOOL')],
                         ids=['chain', 'spool'])
def test_chain_and_spool_supported(wraps, kind):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    mjm = mujoco.MjModel.from_xml_string(f'''
    <mujoco><worldbody><site name="b" pos="1 0 0"/><body><joint/><site name="a"/>
      <site name="side1" pos=".3 .2 0"/><site name="side2" pos=".6 .2 0"/>
      <geom name="one" type="cylinder" size=".1 .2" pos=".3 0 0"/>
      <geom name="two" type="cylinder" size=".1 .2" pos=".6 0 0"/></body></worldbody>
      <tendon><spatial><site site="a"/>{wraps}<site site="b"/></spatial></tendon></mujoco>''')
    assert tendon.build(loader.put_model(mjm)).segment == 'tendon', kind


@pytest.mark.simulator
def test_coefficients_divisor_and_projection():
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string('''
    <mujoco><worldbody>
      <body><joint name="x" type="slide" axis="1 0 0"/><geom size=".1"/><site name="a"/></body>
      <body><joint name="y" type="slide" axis="0 1 0"/><geom size=".1"/><site name="b"/></body>
    </worldbody><tendon>
      <fixed><joint joint="x" coef="-2"/><joint joint="y" coef="3"/></fixed>
      <spatial><pulley divisor="4"/><site site="a"/><site site="b"/></spatial>
      <spatial><site site="a"/><site site="b"/></spatial></tendon></mujoco>''')
    state = mujoco.MjData(mjm)
    state.qpos[:] = (-3, 4)
    model = loader.put_model(mjm)
    states = testing.staged(mjm, [state], *contract.STAGES)
    data = loader.put_data(mjm, states, model, np.float32)
    with _testing.simulator_only():
        result = tendon.build(model).simulate(data)
    want = {'ten_length': np.array([[18, 1.25, 5]], np.float32),
            'ten_J': np.array([[[-2, 3], [-.15, .2], [-.6, .8]]], np.float32)}
    _testing.assert_kernel_fields('tendon', '*', {key: getattr(result, key) for key in want}, want)


@pytest.mark.simulator
def test_coincident_sites():
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture('tendon', 'sensor', 1, 52)
    data.site_xpos.fill(0.)
    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        result = tendon.build(model).simulate(data)
    np.testing.assert_array_equal(result.ten_length, expected.ten_length)
    np.testing.assert_allclose(result.ten_J, expected.ten_J, atol=0)


CASES = {
    'drum': (_SPOOL_XML, [*_SPOOL_QPOS, [2 * np.pi, *([0.] * 8)]]),
    'idlers': (_SPOOL_IDLER_XML, _spool_idler_qpos(7)),
    'pinch': (_PINCH, [[0, 0, 0], [0, -.01, 0], [-12.5, -.01, 0], [0, .05, 0]]),
    'inside': (_INSIDE, [[0, 0, 0, 0], [0, -.45, 0, .2], [.7, -.45, .02, 0], [0, -.35, 0, 0]]),
    'uturn': (_UTURN, [[0.] * 4]),
}


def _fixture(name, nenv):
    xml, positions = CASES[name]
    source = mujoco.MjModel.from_xml_string(xml)
    states = []
    for qpos in positions:
        state = mujoco.MjData(source)
        state.qpos[:] = qpos
        states.append(state)
    states = testing.staged(source, states, *STAGES)
    model = loader.put_model(source)
    _assert_off_half_turns(model, loader.put_data(source, states, model, np.float64))
    return model, loader.put_data(source, [states[idx % len(states)] for idx in range(nenv)], model, np.float32)


def _assert_off_half_turns(model, data):
    """Float32 and MuJoCo may choose adjacent turns within 1e-4 of a half turn."""
    for _, _, sites, geom, _, _, _, joint, address, initial, _, _ in spool_indices(model):
        origin, frame = data.geom_xpos[:, geom[0]], data.geom_xmat[:, geom[0]]
        reference = data.geom_xpos[:, geom[1]] if len(geom) > 1 else data.site_xpos[:, sites[1]]
        anchor, target = (np.einsum('ei,eij->ej', point - origin, frame)[:, :2]
                          for point in (data.site_xpos[:, sites[0]], reference))
        angle = np.arctan2(anchor[:, 0] * target[:, 1] - anchor[:, 1] * target[:, 0],
                           (anchor * target).sum(axis=1))
        aligned = (frame[:, :, 2] * data.xaxis[:, joint]).sum(axis=1) >= 0
        predicted = initial + (data.qpos[:, address] - model.qpos0[address])
        turns = (np.where(aligned, -predicted, predicted) - angle) / (2 * np.pi)
        assert np.all(abs(turns % 1 - .5) >= 1e-4), turns


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
@pytest.mark.parametrize('nenv,group', [(7, 4), (1, 1), (129, 1)])
def test_spool_sim(name, nenv, group):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from tests.support import kernel_contract_checks as _testing

    model, data = _fixture(name, nenv)
    reference = numpy_ref.run(model, data)
    with _testing.simulator_only():
        got = tendon.build(model, group).simulate(data)
    for name in set(tendon.BINDING.writes) - set(tendon.KERNEL_WRITES):
        assert getattr(got, name) is getattr(data, name)
    _testing.assert_kernel_fields('tendon', '*', {key: getattr(got, key) for key in tendon.KERNEL_WRITES},
                                 {key: getattr(reference, key) for key in tendon.KERNEL_WRITES})


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
def test_resident_spool_emit(name):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.runtime import conv as _conv

    model = loader.put_model(mujoco.MjModel.from_xml_string(CASES[name][0]))
    context = _conv.Context(4)
    sizes = {'qpos': (1, model.nq), 'site_xpos': (model.nsite, 3), 'geom_xpos': (model.ngeom, 3),
             'geom_xmat': (model.ngeom, 9), 'xaxis': (model.njnt, 3), 'cdof': (model.nv, 6),
             'subtree_com': (model.nbody, 3), 'ten_length': (model.ntendon, 1), 'ten_J': (model.ntendon, model.nv)}
    for field, shape in sizes.items():
        context.fields[field] = context.temp(*shape)
    resident = context.live
    for _ in range(2):
        tendon.emit(context, model, ())
        assert context.live == resident
        assert context.instructions['DMA'] == 0


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_spool_contract(name, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    path = tmp_path / f'{name}.xml'
    path.write_text(CASES[name][0])
    _testing.check_against_reference('tendon', str(path), 7, 1, 79)
    _testing.check_padding('tendon', str(path))
    for group in (1, 4):
        assert _testing.check_capacity('tendon', str(path), group) > 0
    seconds = _testing.check_compiles('tendon', str(path))
    assert seconds > 0


@pytest.mark.simulator
@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('turns,allowed', [(.5, (0, 1)), (3.5, (3, 4)),
                                           (3.5 - 2e-4, (3,)), (3.5 + 2e-4, (4,))])
def test_half_turn(sign, turns, allowed):
    """At a tie either adjacent winding is valid; outside the band only one is."""
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from tests.support import kernel_contract_checks as _testing

    source = mujoco.MjModel.from_xml_string('''
    <mujoco><worldbody><site name="end" pos="1 0 .2"/>
      <body><joint/><geom name="drum" type="cylinder" size=".1 .1"/>
        <site name="anchor" pos=".1 0 0"/></body></worldbody>
      <tendon><spatial><site site="anchor"/><geom geom="drum" turns="0"/>
        <site site="end"/></spatial></tendon></mujoco>''')
    source.wrap_prm[1] = sign * turns * (2 * np.pi)
    model = loader.put_model(source)
    states = testing.staged(source, [mujoco.MjData(source)], *STAGES)
    data = loader.put_data(source, states, model, np.float32)
    with _testing.simulator_only():
        got = tendon.build(model).simulate(data)
    radius = source.geom_size[model.wrap_objid[1], 0]
    straight = np.sqrt(1 - radius**2)
    planar = [straight + radius * (2 * np.pi * count - np.arccos(radius)) if count else 1 - radius
              for count in allowed]
    assert np.any(np.isclose(got.ten_length.item(), np.hypot(planar, .2), rtol=1e-6, atol=0))


@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_compiled_spool(name, tmp_path):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from tests.support import kernel_contract_checks as _testing

    model, data = _fixture(name, max(7, len(CASES[name][1])))
    kernel = tendon.build(model)
    compiler = compiled_support.fresh()
    _, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                       artifacts_dir=str(tmp_path), simulate_compiled=True)
    reference = numpy_ref.run(model, data)
    want = {key: getattr(reference, key) for key in kernel.writes}
    got = {key: array.reshape(128, *want[key].shape[1:])[:data.nenv]
           for key, array in zip(kernel.output_names, outputs, strict=True)}
    _testing.assert_kernel_fields('tendon', '*', got, want)


def _rotations():
    samples = np.random.default_rng(904).standard_normal((8, 4))
    return samples / np.linalg.norm(samples, axis=1, keepdims=True)


def _inputs(gaps, dtype, quat=None):
    from tests.rigid.tendons.test_tendon_wrap import _model

    source = _model('sphere', '-1 .5 0', '1 .5 0', moving=True)
    normal = np.array([0., 1., 0.])
    if quat is not None:
        source.body_quat[source.site_bodyid] = quat
        mujoco.mju_rotVecQuat(normal, np.array([0., 1., 0.]), quat)
    states = []
    for gap in gaps:
        state = mujoco.MjData(source)
        if gap != 0:
            state.qpos[:3] = -gap * normal
        if quat is not None:
            state.qpos[3:7] = quat
        states.append(state)
    model = loader.put_model(source).cast(dtype)
    data = loader.put_data(source, testing.staged(source, states, *STAGES), model, dtype)
    return source, model, data


def c_frames(source, data, monkeypatch):
    from tests.support.mujoco_reference import mjref

    mjm = mjref.round_model_f32(source) if data.dtype == np.float32 else source
    frames = []
    for row in range(data.nenv):
        state = mujoco.MjData(mjm)
        for name in BINDING.reads:
            target = getattr(state, name)
            target[:] = getattr(data, name)[row].reshape(target.shape)
        mujoco.mj_tendon(mjm, state)
        frames.append(state)
    return mjm, frames


def _geometry(mjm, state):
    geom = mjm.geom('wrap').id
    sites = [mjm.site(name).id for name in ('a', 'b')]
    assert mjm.ntendon == 1 and mjm.nwrap == 3
    assert mjm.geom_type[geom] == mujoco.mjtGeom.mjGEOM_SPHERE
    wrap = mujoco.mjtWrap
    np.testing.assert_array_equal(mjm.wrap_type, [wrap.mjWRAP_SITE, wrap.mjWRAP_SPHERE, wrap.mjWRAP_SITE])
    np.testing.assert_array_equal(mjm.wrap_objid, [sites[0], geom, sites[1]])
    assert mjm.wrap_prm[1] == -1
    center, radius = state.geom_xpos[geom], mjm.geom_size[geom, 0]
    start, end = state.site_xpos[sites]
    delta = end - start
    fraction = (center - start) @ delta / (delta @ delta)
    assert 0 < fraction < 1 and 0 < radius < min(np.linalg.norm(point - center) for point in (start, end))
    foot = start + fraction * delta
    distance2 = (foot - center) @ (foot - center)
    tied = abs(distance2 - radius**2) <= 16 * np.finfo(np.float32).eps * max(distance2, radius**2)
    return geom, start, end, foot, tied


def _mechanics(mjm, state, geom, points):
    """Differentiate straight legs at fixed attachments; tangency cancels contact motion."""
    bodies = mjm.site_bodyid[mjm.wrap_objid[[0, 2]]]
    length = 0.
    moment = np.zeros(mjm.nv)
    if len(points) == 4:
        first, second = points[1:3] - state.geom_xpos[geom]
        angle = np.arctan2(np.linalg.norm(np.cross(first, second)), first @ second)
        length = mjm.geom_size[geom, 0] * angle
        bodies = [bodies[0], mjm.geom_bodyid[geom], mjm.geom_bodyid[geom], bodies[1]]
    for index in range(0, len(points), 2):
        leg = points[index + 1] - points[index]
        size = np.linalg.norm(leg)
        length += size
        jac = np.empty((3, mjm.nv))
        for slot, sign in ((index, -1), (index + 1, 1)):
            mujoco.mj_jac(mjm, state, jac, None, points[slot], bodies[slot])
            moment += sign * (leg / size) @ jac
    return dict(ten_length=np.array([length]), ten_J=moment[None])


def check_sphere(mjm, state, path, mechanics, dtype):
    geom, start, end, foot, tied = _geometry(mjm, state)
    count = state.ten_wrapnum.item()
    expected = state.wrap_xpos.reshape(-1, 3)[:count]
    objects = state.wrap_obj.reshape(-1)[:count]
    if dtype == np.float32 and tied:
        if path['ten_wrapnum'].item() == 4:
            expected = np.stack([start, foot, foot, end])
            objects = np.array([-1, geom, geom, -1], np.int32)
        else:
            expected = np.stack([start, end])
            objects = np.array([-1, -1], np.int32)
    count = len(expected)
    assert count in (2, 4) and state.ten_wrapadr.item() == 0
    for name in ('ten_wrapadr', 'ten_wrapnum', 'wrap_obj'):
        assert path[name].dtype == np.int32, name
    testing.assert_fields(path, dict(ten_wrapadr=state.ten_wrapadr, ten_wrapnum=np.array([count], np.int32)),
                          'tendon', dtype=dtype)
    points = path['wrap_xpos'].reshape(-1, 3)[:count]
    actual = dict(wrap_obj=path['wrap_obj'].reshape(-1)[:count], wrap_xpos=points)
    testing.assert_fields(actual, dict(wrap_obj=objects, wrap_xpos=expected), 'tendon', dtype=dtype)
    points = points.astype(np.float64)
    if count == 4:
        radii = np.linalg.norm(points[1:3] - state.geom_xpos[geom], axis=1)
        testing.assert_fields(dict(wrap_xpos=radii.astype(dtype)),
                              dict(wrap_xpos=np.full(2, mjm.geom_size[geom, 0])), 'tendon', dtype=dtype)
    dense = np.empty((1, mjm.nv))
    mujoco.mju_sparse2dense(dense, state.ten_J, mjm.ten_J_rownnz, mjm.ten_J_rowadr, mjm.ten_J_colind)
    testing.assert_fields(mechanics, dict(ten_length=state.ten_length, ten_J=dense), 'tendon', dtype=dtype)
    testing.assert_fields(mechanics, _mechanics(mjm, state, geom, points), 'tendon', dtype=dtype)


def _row(result, names, row):
    return {name: getattr(result, name)[row] for name in names}


def _kernel(model):
    from neuron_sim.rigid.tendons import tendon_path_from_pose as _tendon_path_from_pose
    from neuron_sim.runtime import conv as _conv

    kernel = _tendon_path_from_pose.build(model, G=1)
    assert kernel.input_names == ('site_xpos', 'geom_xpos', 'geom_xmat')
    assert kernel.output_names == PATH_WRITES and kernel.sbuf_peak <= _conv.CAPACITY
    return kernel


@pytest.mark.parametrize('quat,gaps', [
    pytest.param(None, [0.], id='original'),
    pytest.param(None, np.linspace(-.02, .02, 131), id='normal'),
    *(pytest.param(quat, np.linspace(-.02, .02, 41), id=f'rotation-{index}')
      for index, quat in enumerate(_rotations())),
])
@pytest.mark.parametrize('dtype', [np.float64, pytest.param(np.float32, marks=pytest.mark.simulator)])
def test_gap_scan(monkeypatch, dtype, quat, gaps):
    source, model, data = _inputs(gaps, dtype, quat)
    mjm, frames = c_frames(source, data, monkeypatch)
    reference = numpy_ref.run(model, data)
    results = [reference]
    if dtype == np.float32:
        from tests.support import kernel_contract_checks as _testing

        with _testing.simulator_only():
            results.append(_kernel(model).simulate(data))
    for row, (gap, state) in enumerate(zip(gaps, frames, strict=True)):
        geom, start, end, foot, tied = _geometry(mjm, state)
        assert tied == (gap == 0)
        if quat is None and gap == 0:
            np.testing.assert_array_equal(state.geom_xpos[geom], np.zeros(3))
            np.testing.assert_array_equal([start, foot, end], [[-1, .5, 0], [0, .5, 0], [1, .5, 0]])
            assert mjm.geom_size[geom, 0] == .5
        if gap != 0:
            assert state.ten_wrapnum.item() == (4 if gap < 0 else 2)
        for result in results:
            check_sphere(mjm, state, _row(result, PATH_WRITES, row), _row(reference, MECHANICS_WRITES, row), dtype)


@pytest.mark.compiled
def test_compiled(monkeypatch, tmp_path):
    source, model, data = _inputs([-.02, 0., .02], np.float32)
    mjm, frames = c_frames(source, data, monkeypatch)
    reference = numpy_ref.run(model, data)
    kernel = _kernel(model)
    args, = kernel.batches(data)
    tiles, seconds, counts = compile_program(kernel, args, tmp_path)
    for row, state in enumerate(frames):
        path = {name: tile.reshape(128, *getattr(data, name).shape[1:])[row]
                for name, tile in zip(PATH_WRITES, tiles, strict=True)}
        check_sphere(mjm, state, path, _row(reference, MECHANICS_WRITES, row), np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['branch', 'object', 'point', 'count'])
def test_reject_corruption(monkeypatch, fault):
    from tests.support import kernel_contract_checks as _testing

    source, model, data = _inputs([-.02, 0.], np.float32)
    mjm, frames = c_frames(source, data, monkeypatch)
    reference = numpy_ref.run(model, data)
    with _testing.simulator_only():
        result = _kernel(model).simulate(data)
    row = int(fault != 'branch' and result.ten_wrapnum[1, 0] == 4)
    path = {name: value.copy() for name, value in _row(result, PATH_WRITES, row).items()}
    mechanics = _row(reference, MECHANICS_WRITES, row)
    check_sphere(mjm, frames[row], path, mechanics, np.float32)
    assert path['ten_wrapnum'].item() == 4
    if fault == 'branch':
        path['ten_wrapnum'][:] = 2
        path['wrap_obj'][0] = -1
        path['wrap_xpos'][0] = frames[row].site_xpos.ravel()
    elif fault == 'object':
        path['wrap_obj'][0, 1] = 1
    elif fault == 'point':
        path['wrap_xpos'][0, 3] += .01
    else:
        path['ten_wrapnum'][:] = 3
    with pytest.raises(AssertionError):
        check_sphere(mjm, frames[row], path, mechanics, np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('kind', ['sphere', 'cylinder'])
@pytest.mark.parametrize('first,second,side', [('-1 .5 0', '1 .5 0', None), ('.5 0 0', '0 1 0', None),
                                               ('1 0 0', '0 1 0', '0 0 0')], ids=['tangent', 'surface', 'inside'])
def test_boundary(kind, first, second, side, monkeypatch):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from tests.rigid.tendons.test_tendon_wrap import _model
    from tests.support import kernel_contract_checks as _testing

    source = _model(kind, first, second, side, moving=True)
    model = loader.put_model(source)
    states = testing.staged(source, [mujoco.MjData(source)], *STAGES)
    data = loader.put_data(source, states, model, np.float32)
    reference = numpy_ref.run(model, data)
    with _testing.simulator_only():
        result = tendon.build(model).simulate(data)
    assert set(tendon.KERNEL_WRITES) == set(MECHANICS_WRITES + PATH_WRITES)
    for name in tendon.KERNEL_WRITES:
        assert np.isfinite(getattr(result, name)).all(), name
    got = {name: getattr(result, name) for name in MECHANICS_WRITES}
    _testing.assert_kernel_fields('tendon', '*', got, {name: getattr(reference, name) for name in got})
    if (kind, first, second, side) == ('sphere', '-1 .5 0', '1 .5 0', None):
        mjm, (state,) = c_frames(source, data, monkeypatch)
        path = {name: getattr(result, name)[0] for name in PATH_WRITES}
        check_sphere(mjm, state, path, {name: field[0] for name, field in got.items()}, np.float32)
    else:
        count = reference.ten_wrapnum.item()

        def active(output):
            return dict(ten_wrapadr=output.ten_wrapadr, ten_wrapnum=output.ten_wrapnum,
                        wrap_obj=output.wrap_obj.reshape(-1)[:count],
                        wrap_xpos=output.wrap_xpos.reshape(-1, 3)[:count])

        _testing.assert_kernel_fields('tendon', '*', active(result), active(reference))


@pytest.mark.simulator
@pytest.mark.parametrize('kind', ['sphere', 'cylinder'])
def test_sidesite_changes_in_one_tile(kind):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from tests.rigid.tendons.test_tendon_wrap import _model
    from tests.support import kernel_contract_checks as _testing

    source = _model(kind, '-.5 1 0', '.5 1 0', '0 0 0', moving=True)
    model = loader.put_model(source)
    states = testing.staged(source, [mujoco.MjData(source) for _ in range(7)], *STAGES)
    data = loader.put_data(source, states, model, np.float32)
    data.site_xpos[:, source.site('side').id, 1] = (0., .2, .49, .5, .8, -1., 2.)
    reference = numpy_ref.run(model, data)
    assert np.unique(reference.ten_length).size >= 3
    with _testing.simulator_only():
        result = tendon.build(model, G=4).simulate(data)
    got = {name: getattr(result, name) for name in tendon.KERNEL_WRITES}
    _testing.assert_kernel_fields('tendon', '*', got, {name: getattr(reference, name) for name in got})


@pytest.fixture
def mujoco_reference(monkeypatch):
    from tests.support.mujoco_reference import kernel_compare

    return kernel_compare


@pytest.fixture(scope='module', params=['fixed', 'sphere', 'multi', 'spool'])
def packet(request, tmp_path_factory):
    from tests.rigid.tendons import (
        test_fixed_tendon_replay as fixed_tendon_replay_test,
        test_multi_wrap_replay as multi_wrap_replay_test,
        test_single_wrap_replay as single_wrap_replay_test,
        test_spool_replay as spool_replay_test,
    )

    kind = request.param
    if kind == 'sphere':
        source = single_wrap_replay_test.packet.__wrapped__(SimpleNamespace(param=kind), tmp_path_factory)
    else:
        module = {'fixed': fixed_tendon_replay_test, 'multi': multi_wrap_replay_test, 'spool': spool_replay_test}[kind]
        source = module.packet.__wrapped__(tmp_path_factory)

    def unpack(archive):
        binary = archive['model_mjb'].tobytes()
        mjm = mujoco.MjModel.from_binary_path('model.mjb', {'model.mjb': binary})
        return kind, mjm, {name: archive[name][:2].copy() for name in BINDING.reads}

    if isinstance(source, dict):
        return unpack(source)
    with np.load(source, allow_pickle=False) as archive:
        return unpack(archive)


def _reference(mujoco_reference, mjm, data):
    segment = mujoco_reference.seglib.get('tendon')
    records = []
    for env in range(data.nenv):
        state = mujoco.MjData(mjm)
        for name in BINDING.reads:
            target = getattr(state, name)
            target[:] = getattr(data, name)[env].reshape(target.shape)
        mujoco.mj_tendon(mjm, state)
        records.append(mujoco_reference.runner.snapshot(segment, mjm, state, {}))
    return mujoco_reference.runner.Case(segment, 'tendon', '*', 'inline', '', data.nenv, 903, 1, 1, mjm, mjm, [],
                                        records, {})


def _kernel_check(mujoco_reference, case, fields, dtype):
    level = np.dtype(dtype).name
    tolerances = mujoco_reference.metrics.CaseTolerances(mujoco_reference.metrics.Tolerances.load(), {})
    checks = mujoco_reference.runner.compare(case, fields, tolerances, level, level)
    assert len(checks) == 6 and all(check.ok for check in checks), [check.line() for check in checks]


def _fields(data):
    return {name: getattr(data, name) for name in BINDING.writes}


def _launch(model, data, folder=None):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    batches = []
    simulate = _conv.Kernel.simulate_batch

    def capture(leaf, *args):
        tiles = simulate(leaf, *args)
        batches.append((leaf, args, tiles))
        return tiles

    with patch.object(_conv.Kernel, 'simulate_batch', capture), _testing.simulator_only():
        result = launcher.run_segment(model, data, 'tendon', device='sim')
    assert len(batches) == (data.nenv + 127) // 128
    compiled = {name: [] for name in BINDING.writes}
    for index, (leaf, args, tiles) in enumerate(batches):
        assert leaf.output_names == KERNEL_WRITES == BINDING.writes
        assert leaf.sbuf_peak <= _conv.CAPACITY
        start = 128 * index
        for name, tile in zip(leaf.output_names, tiles, strict=True):
            actual = getattr(result, name)[start:start + 128]
            assert tile.dtype == actual.dtype
            np.testing.assert_array_equal(tile[:len(actual), 0], actual)
        if folder is not None:
            directory = folder / str(index)
            directory.mkdir(parents=True)
            outputs, seconds, counts = compile_program(leaf, args, directory)
            for name, tile in zip(leaf.output_names, outputs, strict=True):
                assert tile.dtype == getattr(result, name).dtype
                compiled[name].append(tile[:, 0])
    replay = {name: np.concatenate(parts)[:data.nenv] for name, parts in compiled.items() if parts}
    return result, replay


def _initial(model, size, dtype):
    data = loader.make_data(model, size, dtype)
    return data.replace(**{name: np.full_like(field, -77) for name, field in _fields(data).items()})


@pytest.mark.simulator
def test_double_layout(packet, mujoco_reference):
    _, mjm, poses = packet
    model = loader.put_model(mjm).cast(np.float64)
    data = _initial(model, 2, np.float64).replace(**{name: values.astype(np.float64) for name, values in poses.items()})
    case = _reference(mujoco_reference, mjm, data)
    result = launcher.run_segment(model, data, 'tendon', device='reference')
    _kernel_check(mujoco_reference, case, _fields(result), np.float64)


@pytest.mark.parametrize('dtype', [np.float64, pytest.param(np.float32, marks=pytest.mark.simulator)])
def test_common_tangent(dtype, mujoco_reference):
    from tests.rigid.tendons.test_multiwrap_path import _TANGENT, _check_tangencies

    mjm = mujoco.MjModel.from_xml_string(_TANGENT)
    if dtype == np.float32:
        mjm = mujoco_reference.mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    state = mujoco.MjData(mjm)
    mujoco.mj_kinematics(mjm, state)
    mujoco.mj_comPos(mjm, state)
    inputs = loader.put_data(mjm, [state], model, dtype)
    data = _initial(model, 1, dtype).replace(**{name: getattr(inputs, name) for name in BINDING.reads})
    case = _reference(mujoco_reference, mjm, data)
    numpy_ref = launcher.run_segment(model, data, 'tendon', device='reference')
    if dtype == np.float64:
        _kernel_check(mujoco_reference, case, _fields(numpy_ref), dtype)
        return
    expected = case.expected[0]['dense']
    actual, _ = _launch(model, data)
    for result in (numpy_ref, actual):
        fields = _fields(result)
        testing.assert_fields(fields, {name: expected[name][None] for name in ('ten_length', 'ten_J', 'ten_wrapadr')},
                              'tendon', dtype=dtype)
        np.testing.assert_array_equal(result.ten_wrapnum[0, 0], expected['ten_wrapnum'][0])
        for index in (0, 1):
            objects, positions = tendon_path_slice(*(fields[name] for name in PATH_WRITES), 0, index)
            path = dict(wrap_obj=objects, wrap_xpos=positions)
            assert len(objects) == result.ten_wrapnum[0, index]
            if index == 1:
                _check_tangencies(mjm, state, dict(path, ten_wrapnum=result.ten_wrapnum[:, index]))
            else:
                ids, xyz = tendon_path_slice(*(expected[name][None] for name in PATH_WRITES), 0, index)
                testing.assert_fields(path, dict(wrap_obj=ids, wrap_xpos=xyz), 'tendon', dtype=dtype)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_formal_frames(packet, nenv, mujoco_reference, tmp_path):
    kind, source, poses = packet
    rows = np.arange(nenv) % 2
    if nenv == 129:
        rows[-1] = 1
    mjm = mujoco_reference.mjref.round_model_f32(source)
    model = loader.put_model(mjm).cast(np.float32)
    data = _initial(model, nenv, np.float32)
    history = []
    for frame, selection in enumerate((rows, 1 - rows, rows)):
        data = data.replace(**{name: values[selection] for name, values in poses.items()})
        case = _reference(mujoco_reference, mjm, data)
        numpy_ref = launcher.run_segment(model, data, 'tendon', device='reference')
        _kernel_check(mujoco_reference, case, _fields(numpy_ref), np.float32)
        compile_frame = kind == 'sphere' and (nenv == 129 and frame == 0 or nenv == 1 and frame < 2)
        data, replay = _launch(model, data, tmp_path / str(frame) if compile_frame else None)
        _kernel_check(mujoco_reference, case, _fields(data), np.float32)
        if replay:
            _kernel_check(mujoco_reference, case, replay, np.float32)
        history.append(data)
        if kind == 'sphere' and nenv == 129 and frame == 0:
            assert data.ten_wrapnum[0, 0] != data.ten_wrapnum[-1, 0]
            wrong = _fields(data)
            for name in PATH_WRITES:
                wrong[name] = wrong[name].copy()
                wrong[name][-1] = wrong[name][0]
            with pytest.raises(AssertionError):
                _kernel_check(mujoco_reference, case, wrong, np.float32)
        if kind == 'sphere' and frame == 1:
            wrong = _fields(data)
            wrong['wrap_obj'] = history[0].wrap_obj.copy()
            with pytest.raises(AssertionError):
                _kernel_check(mujoco_reference, case, wrong, np.float32)
    if kind == 'sphere':
        assert [state.ten_wrapnum[0, 0] for state in history] == [4, 2, 4]


@pytest.mark.simulator
@pytest.mark.parametrize('packet', ['sphere'], indirect=True)
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_pose_sweep(packet, dtype, mujoco_reference):
    _, source, poses = packet
    mjm = mujoco_reference.mjref.round_model_f32(source) if dtype == np.float32 else source
    model = loader.put_model(mjm).cast(dtype)
    samples = np.random.default_rng(903).standard_normal((8, 4))
    rotations = np.empty((len(samples), 3, 3))
    for matrix, sample in zip(rotations, samples, strict=True):
        mujoco.mju_quat2Mat(matrix.ravel(), sample / np.linalg.norm(sample))
    data = _initial(model, len(rotations) + 1, dtype)
    matrices = np.concatenate([np.eye(3)[None], rotations])
    for weight in np.linspace(0, 1, 22):
        inputs = {}
        for name, values in poses.items():
            first, last = values.astype(np.float64)
            value = first + weight * (last - first)
            if name == 'geom_xmat':
                np.testing.assert_array_equal(first, last)
                batch = matrices[:, None] @ value
            elif name == 'qpos':
                batch = np.broadcast_to(value, (data.nenv, *value.shape)).copy()
            else:
                batch = (value.reshape(-1, 3) @ matrices.transpose(0, 2, 1)).reshape(data.nenv, *value.shape)
            inputs[name] = batch.astype(dtype)
        data = data.replace(**inputs)
        case = _reference(mujoco_reference, mjm, data)
        numpy_ref = launcher.run_segment(model, data, 'tendon', device='reference')
        _kernel_check(mujoco_reference, case, _fields(numpy_ref), dtype)
        if dtype == np.float32:
            data, _ = _launch(model, data)
            _kernel_check(mujoco_reference, case, _fields(data), dtype)
        else:
            data = numpy_ref
