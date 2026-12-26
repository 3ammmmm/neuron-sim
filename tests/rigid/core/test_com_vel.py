# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth_test.py (MuJoCo 4.1.0).
# Changes: C reference, batched states, joint coverage.
"""MuJoCo C reference checks for body velocities and motion DoF derivatives, then the kernel against the reference.

The last part replays frozen com_vel inputs across two G=1 batches, independently of the kernel comparison tool.
"""

from dataclasses import fields, replace

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.core.com_vel import reference as numpy_ref
from neuron_sim.rigid.core.com_vel.reference import run
from neuron_sim.rigid.core.com_vel.static import BINDING, velocity_groups
from neuron_sim.runtime import launcher, loader
from neuron_sim.types import EnableBit
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing

_BRANCHING = """
<mujoco>
  <compiler angle="radian"/>
  <default><geom size=".12" mass="1" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body pos=".2 -.1 1"><freejoint/><geom type="box" size=".1 .2 .3"/>
      <body pos=".3 .2 .1"><geom/>
        <body pos=".2 .1 .4">
          <joint type="slide" axis="1 2 3" range="-.3 .6"/>
          <joint type="hinge" axis="2 -1 3" range="-.8 1.2"/>
          <joint type="slide" axis="-1 3 2" range="-.2 .4"/><geom/>
          <body pos=".1 .3 .2"><joint type="ball"/><geom/>
            <body pos=".1 -.2 .1"><geom/></body>
          </body>
        </body>
        <body pos="-.3 .2 .1"><joint type="ball"/><geom/></body>
        <body pos=".2 -.3 .2"><joint type="hinge" axis="1 1 0"/><geom/></body>
        <body pos="-.2 -.3 .1"><joint type="hinge" axis="0 1 1"/><geom/></body>
      </body>
    </body>
    <body pos="2 0 1"><joint type="slide" axis="1 0 1"/><geom/></body>
  </worldbody>
</mujoco>
"""


def _check(mjm, sources, dtype, name="*"):
    before = testing.staged(mjm, sources, "mj_fwdPosition")
    expected = testing.staged(mjm, before, "mj_comVel")
    m = loader.put_model(mjm).cast(dtype)
    d = loader.put_data(mjm, before, m, dtype)
    d.cvel.fill(np.nan)
    d.cdof_dot.fill(np.nan)
    snapshot = {
        field.name: getattr(d, field.name).copy()
        for field in fields(d)
        if isinstance(getattr(d, field.name), np.ndarray)
    }
    result = launcher.run_segment(m, d, "com_vel", device="reference")
    testing.assert_fields(
        {field: getattr(result, field) for field in BINDING.writes},
        {field: np.stack([getattr(source, field) for source in expected]) for field in BINDING.writes},
        "com_vel",
        name,
        dtype,
    )
    assert result is not d
    for field, original in snapshot.items():
        np.testing.assert_array_equal(getattr(d, field), original)
        if field not in BINDING.writes:
            assert getattr(result, field) is getattr(d, field)
    assert launcher.last_run()["device"] == "reference"
    return m, d, result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 4])
@pytest.mark.parametrize("joint", ["free", "ball", "slide", "hinge"])
def test_single_joint(joint, nenv, dtype):
    mjm = mujoco.MjModel.from_xml_string(f"""
      <mujoco><worldbody><body pos=".2 -.3 1">
        <joint type="{joint}"/><geom type="box" size=".1 .2 .3" mass="1"/>
      </body></worldbody></mujoco>
    """)
    _check(mjm, testing.states(mjm, nenv, seed=17), dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 4, 129])
@pytest.mark.parametrize("state", ["random", "zero", "limits"])
def test_branching_and_joint_order(nenv, dtype, state):
    mjm = mujoco.MjModel.from_xml_string(_BRANCHING)
    sources = testing.states(mjm, nenv, seed=82)
    for env, source in enumerate(sources):
        if state == "zero":
            source.qvel.fill(0)
        elif state == "limits":
            for joint in np.flatnonzero(mjm.jnt_limited):
                source.qpos[mjm.jnt_qposadr[joint]] = mjm.jnt_range[joint, env % 2]
        else:
            mujoco.mj_integratePos(mjm, source.qpos, source.qvel, 0.37)
    _check(mjm, sources, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
def test_smooth_cvel_cdof_dot(name, dtype):
    mjm = testing.model(name)
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    sources = testing.states(mjm, 4, seed=9)
    rng = np.random.default_rng(12)
    for source in sources:
        mujoco.mj_step(mjm, source, 10)
        source.mocap_pos[:] = rng.random(source.mocap_pos.shape)
        source.mocap_quat[:] = rng.random(source.mocap_quat.shape)
        mujoco.mj_forward(mjm, source)
    _check(mjm, sources, dtype, name)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [0, 1, 4])
def test_welded_only_and_empty_batch(nenv, dtype):
    mjm = mujoco.MjModel.from_xml_string("""
      <mujoco><worldbody><body><body pos="1 0 0"><geom size=".1"/></body></body></worldbody></mujoco>
    """)
    m = loader.put_model(mjm).cast(dtype)
    d = loader.make_data(m, nenv, dtype)
    result = run(m, d)
    testing.assert_fields(
        {field: getattr(result, field) for field in BINDING.writes},
        {"cvel": np.zeros((nenv, mjm.nbody, 6)), "cdof_dot": np.zeros((nenv, 0, 6))},
        "com_vel",
        dtype=dtype,
    )


def test_static_cache_and_unsupported_options():
    mjm = mujoco.MjModel.from_xml_string(_BRANCHING)
    m = loader.put_model(mjm)
    groups = velocity_groups(m)
    assert velocity_groups(m) is groups
    for entries in groups.values():
        for local_ids, joints in entries:
            assert local_ids.dtype == np.int32 and not local_ids.flags.writeable
            for _, dofs in joints:
                assert dofs.dtype == np.int32 and not dofs.flags.writeable
    d = loader.make_data(m, 1)
    sleeping = replace(m, opt=replace(m.opt, enableflags=int(EnableBit.SLEEP)))
    with pytest.raises(NotImplementedError, match="SLEEP"):
        run(sleeping, d)
    arrays = dict(m.arrays)
    arrays["jnt_type"] = m.jnt_type.copy()
    arrays["jnt_type"][0] = 99
    with pytest.raises(NotImplementedError, match="joint type 99"):
        run(replace(m, arrays=arrays), d)


@pytest.fixture
def position_stage(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, "com_vel", ("mj_fwdPosition",))


@pytest.mark.simulator
@pytest.mark.usefixtures("position_stage")
def test_binding():
    from neuron_sim.rigid.core.com_vel import kernel as com_vel

    assert com_vel.BINDING is numpy_ref.BINDING is BINDING


@pytest.mark.simulator
@pytest.mark.usefixtures("position_stage")
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
@pytest.mark.parametrize(("nenv", "group"), [(1, 1), (7, 2), (129, 1)])
def test_kernel_vs_reference(name, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference("com_vel", name, nenv, group, 107)


@pytest.mark.simulator
@pytest.mark.usefixtures("position_stage")
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding("com_vel", name)


@pytest.mark.simulator
@pytest.mark.usefixtures("position_stage")
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
@pytest.mark.parametrize("group", [1, 4])
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity("com_vel", name, group) > 0


@pytest.mark.compiled
@pytest.mark.usefixtures("position_stage")
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
def test_compile(name):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles("com_vel", name) > 0


@pytest.mark.compiled
@pytest.mark.usefixtures("position_stage")
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
def test_compiled_program(name, tmp_path):
    from neuron_sim.rigid.core.com_vel import kernel as com_vel
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled_support.fresh()
    model, data = _testing.fixture("com_vel", name, 7, 107)
    kernel = com_vel.build(model)
    expected = numpy_ref.run(model, data)
    neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert neff is not None
    got = {key: array[:data.nenv, 0] for key, array in zip(kernel.writes, outputs, strict=True)}
    _testing.assert_kernel_fields("com_vel", name, got, {key: getattr(expected, key) for key in kernel.writes})


@pytest.mark.simulator
@pytest.mark.usefixtures("position_stage")
@pytest.mark.parametrize("joint", ["free", "ball", "slide", "hinge", "welded"])
def test_inline_joint(joint):
    from neuron_sim.rigid.core.com_vel import kernel as com_vel
    from tests.support import kernel_contract_checks as _testing

    joint_xml = "" if joint == "welded" else f'<joint type="{joint}"/>'
    body = f'<body>{joint_xml}<geom size=".1"/><body pos=".2 .3 .4"><geom size=".1"/></body></body>'
    if joint not in ("free", "welded"):
        body = f'<body><freejoint/><geom size=".1"/>{body}</body>'
    mjm = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{body}</worldbody></mujoco>")
    model = loader.put_model(mjm)
    sources = testing.staged(mjm, testing.states(mjm, 7, 91), "mj_fwdPosition")
    data = loader.put_data(mjm, sources, model, np.float32)
    data.cvel.fill(np.nan)
    data.cdof_dot.fill(np.nan)
    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        actual = com_vel.build(model).simulate(data)
    _testing.assert_kernel_fields("com_vel", "*", {key: getattr(actual, key) for key in BINDING.writes},
                                  {key: getattr(expected, key) for key in BINDING.writes})


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    from neuron_sim.rigid.core.com_vel import kernel as com_vel

    mjm = testing.model("pendula")
    sources = testing.staged(mjm, testing.states(mjm, 2, seed=22), "mj_fwdPosition")
    targets = testing.staged(mjm, sources, "mj_comVel")
    order = np.arange(129) % 2
    order[-1] = 1
    inputs = {name: np.stack([getattr(source, name) for source in sources]).astype(np.float32)[order]
              for name in BINDING.reads}
    expected = {name: np.stack([getattr(source, name) for source in targets])[order] for name in BINDING.writes}
    path = tmp_path_factory.mktemp("com_vel") / "pendula.npz"
    np.savez(path, **inputs)
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == set(BINDING.reads)
        restored = {name: archive[name] for name in BINDING.reads}
    for name, array in restored.items():
        assert array.dtype == np.float32 and array.shape == inputs[name].shape
        assert array.tobytes() == inputs[name].tobytes()
    model = loader.put_model(mjm)
    return com_vel.build(model, G=1), model, restored, expected


def replay(kernel, model, inputs):
    from tests.support import kernel_contract_checks as _testing

    data = loader.make_data(model, len(inputs["qvel"]), np.float32).replace(**inputs)
    with _testing.simulator_only():
        output = kernel.simulate(data)
    return {name: getattr(output, name) for name in BINDING.writes}


def check(actual, expected):
    testing.assert_fields(actual, expected, BINDING.segment, "pendula", np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_frozen_replay(packet, nenv):
    kernel, model, restored, expected = packet
    actual = replay(kernel, model, {name: array[:nenv] for name, array in restored.items()})
    check(actual, {name: array[:nenv] for name, array in expected.items()})


@pytest.mark.simulator
def test_tail_isolation(packet):
    kernel, model, restored, expected = packet
    baseline = replay(kernel, model, restored)
    changed = {name: array.copy() for name, array in restored.items()}
    for array in changed.values():
        array[-1] = array[0]
    actual = replay(kernel, model, changed)
    for name in BINDING.writes:
        assert actual[name][:128].tobytes() == baseline[name][:128].tobytes(), name
        assert not np.array_equal(actual[name][128], baseline[name][128]), name
    check(actual, {name: np.concatenate((array[:128], array[:1])) for name, array in expected.items()})
    with pytest.raises(AssertionError, match="cvel"):
        check({"cvel": actual["cvel"][128:]}, {"cvel": expected["cvel"][128:]})
