"""RNE reference checks against MuJoCo C, including acceleration mode, then the kernel against the reference.

The last part freezes two same-pose RNE cases and replays only their persisted ports.
"""

import copy
from dataclasses import fields, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.core.rne import reference as rne
from neuron_sim.rigid.core.rne import reference as numpy_ref
from neuron_sim.rigid.core.rne.static import BINDING
from neuron_sim.runtime import launcher, loader
from neuron_sim.types import DisableBit, EnableBit
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing

_TREE = """
<mujoco>
  <option gravity="1.3 -2.1 -9.4"/>
  <worldbody>
    <body pos="0 0 2" gravcomp="0.7">
      <freejoint/>
      <geom type="box" size="0.2 0.3 0.4"/>
      <body pos="0.3 0.1 0.4">
        <joint type="hinge" axis="1 2 3" range="-40 70" armature="0.2"/>
        <joint type="slide" axis="0 1 0" range="-0.2 0.4"/>
        <geom size="0.12" pos="0.1 0.2 0"/>
        <body pos="0.2 0 0"><geom size="0.1"/></body>
      </body>
      <body pos="-0.2 0.4 0.1">
        <joint type="ball"/><geom type="box" size="0.1 0.2 0.15"/>
      </body>
      <body pos="0 0.2 -0.3">
        <geom size="0.1"/>
        <body pos="0.1 0.2 0.3">
          <joint axis="1 0 0"/><geom size="0.15" pos="0 0.2 0.1"/>
        </body>
      </body>
    </body>
    <body pos="2 0 1">
      <joint type="slide" axis="1 0 1"/><geom size="0.2"/>
    </body>
  </worldbody>
</mujoco>
"""


def _check(mjm, nenv, dtype, flg_acc=False, zero_velocity=False, limits=False):
    sources = testing.states(mjm, nenv, seed=817)
    rng = np.random.default_rng(312)
    expected = []
    for source in sources:
        mujoco.mj_integratePos(mjm, source.qpos, rng.normal(size=mjm.nv), 0.3)
        if limits:
            for joint in range(mjm.njnt):
                if mjm.jnt_limited[joint] and mjm.jnt_type[joint] in (
                    mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE
                ):
                    source.qpos[mjm.jnt_qposadr[joint]] = mjm.jnt_range[joint, 1]
        if zero_velocity:
            source.qvel[:] = 0
        mujoco.mj_fwdPosition(mjm, source)
        mujoco.mj_comVel(mjm, source)
        source.qacc[:] = rng.normal(size=mjm.nv)
        result = np.empty(mjm.nv)
        mujoco.mj_rne(mjm, source, int(flg_acc), result)
        expected.append(result)

    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    data.qfrc_bias.fill(np.nan)
    snapshot = {field.name: getattr(data, field.name).copy() for field in fields(data)
                if field.name not in ("nenv", "dtype")}
    output = rne.rne(model, data, True) if flg_acc else launcher.run_segment(model, data, "rne", device="reference")
    assert output is not data
    assert output.qfrc_bias is not data.qfrc_bias
    for name, original in snapshot.items():
        np.testing.assert_array_equal(getattr(data, name), original, err_msg=name)
        if name != "qfrc_bias":
            assert getattr(output, name) is getattr(data, name)
    testing.assert_fields(
        {"qfrc_bias": output.qfrc_bias}, {"qfrc_bias": np.stack(expected)}, "rne", dtype=dtype
    )
    return output


@pytest.mark.parametrize("name", ["pendula", "humanoid", "tendon"])
@pytest.mark.parametrize("nenv", [1, 4])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("flg_acc", [False, True])
def test_smooth(name, nenv, dtype, flg_acc):
    _check(testing.model(name), nenv, dtype, flg_acc=flg_acc)


@pytest.mark.parametrize("nenv", [1, 4])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("flg_acc", [False, True])
def test_branched_tree_and_joint_limits(nenv, dtype, flg_acc):
    _check(mujoco.MjModel.from_xml_string(_TREE), nenv, dtype, flg_acc=flg_acc, limits=True)


@pytest.mark.parametrize("nenv", [1, 4])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("disable_gravity", [False, True])
def test_zero_velocity_gravity(nenv, dtype, disable_gravity):
    mjm = mujoco.MjModel.from_xml_string(_TREE)
    if disable_gravity:
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_GRAVITY
    output = _check(mjm, nenv, dtype, zero_velocity=True)
    if disable_gravity:
        np.testing.assert_array_equal(output.qfrc_bias, 0)
    else:
        assert np.any(output.qfrc_bias != 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_disable_gravity(dtype):
    mjm = mujoco.MjModel.from_xml_string("""
      <mujoco><option><flag gravity="disable"/></option>
      <worldbody><body><freejoint/><geom size="0.1"/></body></worldbody></mujoco>
    """)
    output = _check(mjm, 4, dtype, zero_velocity=True)
    np.testing.assert_array_equal(output.qfrc_bias, 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_gravity_disabled_with_velocity(dtype):
    mjm = mujoco.MjModel.from_xml_string(_TREE)
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_GRAVITY
    output = _check(mjm, 4, dtype, flg_acc=True)
    assert np.any(output.qfrc_bias != 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_no_dofs(dtype):
    mjm = mujoco.MjModel.from_xml_string("""
      <mujoco><worldbody><body pos="0 0 1"><geom size="0.1"/></body></worldbody></mujoco>
    """)
    output = _check(mjm, 4, dtype, flg_acc=True)
    assert output.qfrc_bias.shape == (4, 0)


def test_sleep_rejected():
    model = loader.put_model(testing.model("pendula"))
    model = replace(model, opt=replace(model.opt, enableflags=EnableBit.SLEEP))
    with pytest.raises(NotImplementedError, match="SLEEP"):
        rne.run(model, loader.make_data(model, 1))


def test_reference_binding():
    assert rne.BINDING.segment == "rne"
    assert set(rne.BINDING.reads) == {"qvel", "cinert", "cdof", "cdof_dot", "cvel"}
    assert rne.BINDING.writes == ("qfrc_bias",)


@pytest.fixture
def rne_stages(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, "rne", ("mj_fwdPosition", "mj_comVel"))


@pytest.mark.simulator
@pytest.mark.usefixtures("rne_stages")
def test_kernel_binding():
    from neuron_sim.rigid.core.rne import kernel as rne

    assert rne.BINDING is numpy_ref.BINDING is BINDING


@pytest.mark.simulator
@pytest.mark.usefixtures("rne_stages")
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
@pytest.mark.parametrize(("nenv", "group"), [(1, 1), (7, 4), (129, 1)])
def test_against_reference(name, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference("rne", name, nenv, group, 109)


@pytest.mark.simulator
@pytest.mark.usefixtures("rne_stages")
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding("rne", name)


@pytest.mark.simulator
@pytest.mark.usefixtures("rne_stages")
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
@pytest.mark.parametrize("group", [1, 4])
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity("rne", name, group) > 0


@pytest.mark.compiled
@pytest.mark.usefixtures("rne_stages")
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
def test_compiles(name):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles("rne", name) > 0


@pytest.mark.compiled
@pytest.mark.usefixtures("rne_stages")
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
def test_compiled_program(name, tmp_path):
    from neuron_sim.rigid.core.rne import kernel as rne
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled_support.fresh()
    model, data = _testing.fixture("rne", name, 7, 109)
    kernel = rne.build(model)
    expected = numpy_ref.run(model, data).qfrc_bias
    neff, compiled = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    _testing.assert_kernel_fields("rne", name, {"qfrc_bias": compiled[:7, 0]}, {"qfrc_bias": expected})


@pytest.mark.simulator
@pytest.mark.usefixtures("rne_stages")
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
@pytest.mark.parametrize(("gravity_off", "zero_velocity", "flg_acc"), [
    (False, True, False), (True, True, False), (True, False, False), (False, False, True),
])
def test_force_modes(name, gravity_off, zero_velocity, flg_acc):
    from neuron_sim.rigid.core.rne import kernel as rne
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model(name)
    if gravity_off:
        mjm.opt.disableflags |= int(DisableBit.GRAVITY)
    sources = testing.states(mjm, 7, 103)
    rng = np.random.default_rng(104)
    expected = []
    for source in sources:
        if zero_velocity:
            source.qvel.fill(0)
        mujoco.mj_fwdPosition(mjm, source)
        mujoco.mj_comVel(mjm, source)
        source.qacc[:] = rng.normal(size=mjm.nv)
        force = np.empty(mjm.nv)
        mujoco.mj_rne(mjm, source, int(flg_acc), force)
        expected.append(force)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, sources, model, np.float32)
    kernel = rne._build(model, 1, True) if flg_acc else rne.build(model)
    with _testing.simulator_only():
        actual = kernel.simulate(data).qfrc_bias
    _testing.assert_kernel_fields("rne", name, {"qfrc_bias": actual}, {"qfrc_bias": np.asarray(expected, np.float32)})
    if gravity_off and zero_velocity:
        np.testing.assert_array_equal(actual, 0)


def check(actual, expected):
    testing.assert_fields({"qfrc_bias": actual}, {"qfrc_bias": expected}, BINDING.segment, "pendula", np.float32)


@pytest.fixture(scope="module")
def packets(tmp_path_factory):
    mjm = testing.model("pendula")
    moving, = testing.states(mjm, 1, seed=27)
    still = copy.copy(moving)
    still.qvel[:] = 0
    sources = testing.staged(mjm, [still, moving], "mj_fwdPosition", "mj_comVel")
    np.testing.assert_array_equal(sources[0].qpos, sources[1].qpos)

    expected = []
    for source in sources:
        bias = np.empty(mjm.nv, dtype=np.float64)
        mujoco.mj_rne(mjm, source, 0, bias)
        assert np.isfinite(bias).all()
        expected.append(bias)
    with pytest.raises(AssertionError, match="qfrc_bias:"):
        check(np.zeros(mjm.nv, dtype=np.float32), expected[0])
    with pytest.raises(AssertionError, match="qfrc_bias:"):
        check(expected[0].astype(np.float32), expected[1])

    folder = tmp_path_factory.mktemp("rne")
    paths = []
    for label, source, bias in zip(("still", "moving"), sources, expected, strict=True):
        fields = {name: getattr(source, name).astype(np.float32) for name in BINDING.reads}
        fields["qfrc_bias"] = bias
        path = folder / f"{label}.npz"
        np.savez(path, **fields)
        with np.load(path, allow_pickle=False) as archive:
            assert set(archive.files) == set(BINDING.reads + BINDING.writes)
            for name, original in fields.items():
                restored = archive[name]
                assert (restored.shape, restored.dtype) == (original.shape, original.dtype), name
                assert restored.tobytes() == original.tobytes(), name
        paths.append(path)
    return loader.put_model(mjm), paths


@pytest.mark.simulator
@pytest.mark.parametrize("nenv,first", [(1, 0), (1, 1), (7, 0), (129, 1)])
def test_replay(packets, nenv, first):
    from neuron_sim.rigid.core.rne import kernel as rne
    from tests.support import kernel_contract_checks as _testing

    model, paths = packets
    cases = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            cases.append(dict(archive))
    order = (np.arange(nenv) + first) % 2
    ports = {name: np.stack([case[name] for case in cases])[order] for name in BINDING.reads}
    data = loader.make_data(model, nenv, np.float32).replace(**ports)
    kernel = rne.build(model, G=1)
    with _testing.simulator_only():
        output = kernel.simulate(data)
    assert output.qfrc_bias.shape == (nenv, model.nv)
    for actual, index in zip(output.qfrc_bias, order, strict=True):
        check(actual, cases[index]["qfrc_bias"])
