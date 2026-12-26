"""Compare com_pos with independent MuJoCo C snapshots in both precisions, then the kernel against the reference.

The last part replays both simulator levels from the same two-pose MuJoCo packet.
"""

import os
from dataclasses import fields, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.core.com_pos import reference as com_pos
from neuron_sim.rigid.core.com_pos import reference as numpy_ref
from neuron_sim.rigid.core.com_pos.static import BINDING, leaves, tables
from neuron_sim.runtime import launcher, loader
from neuron_sim.types import EnableBit
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing

_TREE = """
<mujoco>
  <compiler fusestatic="false"/>
  <worldbody>
    <body name="free" pos="0 0 2" euler="20 30 40">
      <freejoint/>
      <inertial pos="0.1 -0.2 0.3" euler="30 10 50" mass="2" diaginertia="0.2 0.3 0.4"/>
      <body name="hinge" pos="0.4 0.2 0.1">
        <joint axis="1 2 3" pos="0.1 0 0.2" range="-40 70"/>
        <geom type="box" size="0.1 0.2 0.3" pos="0.2 0.1 0"/>
        <body name="massless" pos="0.5 0.3 0.2"/>
      </body>
      <body name="ball" pos="-0.3 0.4 0.2" euler="10 25 15">
        <joint type="ball" pos="0.1 -0.2 0.3"/>
        <geom type="box" size="0.3 0.2 0.1"/>
      </body>
      <body name="massless_parent" pos="0.2 -0.1 0.4">
        <body pos="0.3 0.2 0.1"><geom size="0.2"/></body>
      </body>
    </body>
    <body name="slide" pos="3 0 1" euler="15 35 25">
      <joint type="slide" axis="1 2 1" range="-0.2 0.4"/>
      <geom size="0.2" pos="0.2 -0.3 0.1"/>
    </body>
    <body name="static" pos="5 1 2"><geom size="0.3"/></body>
  </worldbody>
</mujoco>
"""


def test_shared_binding():
    assert com_pos.BINDING is BINDING
    assert BINDING.segment == "com_pos"
    assert BINDING.reads == ("xpos", "xipos", "ximat", "xmat", "xanchor", "xaxis")
    assert BINDING.writes == ("subtree_com", "cinert", "cdof")


def _check(mjm, nenv, dtype, boundary=False, far=False):
    sources = testing.states(mjm, nenv, seed=1289)
    rng = np.random.default_rng(591)
    for source in sources:
        mujoco.mj_integratePos(mjm, source.qpos, rng.normal(size=mjm.nv), 0.7)
        if far:
            source.qpos[:3] += (1e4, -2e4, 3e4)
        if boundary:
            source.qvel[:] = 0
            for joint in range(mjm.njnt):
                if mjm.jnt_limited[joint] and mjm.jnt_type[joint] in (
                    mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE,
                ):
                    source.qpos[mjm.jnt_qposadr[joint]] = mjm.jnt_range[joint, 1]
        mujoco.mj_kinematics(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    for name in com_pos.BINDING.writes:
        getattr(data, name).fill(np.nan)
    snapshot = {field.name: getattr(data, field.name).copy() for field in fields(data)
                if field.name not in ("nenv", "dtype")}
    output = launcher.run_segment(model, data, "com_pos", device="reference")
    assert output is not data
    for name, value in snapshot.items():
        np.testing.assert_array_equal(getattr(data, name), value, err_msg=name)
        if name not in com_pos.BINDING.writes:
            assert getattr(output, name) is getattr(data, name)
    expected = testing.staged(mjm, sources, "mj_comPos")
    testing.assert_fields(
        {name: getattr(output, name) for name in com_pos.BINDING.writes},
        {name: np.stack([getattr(source, name) for source in expected])
         for name in com_pos.BINDING.writes}, "com_pos", dtype=dtype,
    )
    assert output.subtree_com.shape == (nenv, mjm.nbody, 3)
    assert output.cinert.shape == (nenv, mjm.nbody, 10)
    assert output.cdof.shape == (nenv, mjm.nv, 6)
    np.testing.assert_array_equal(output.cinert[:, 0], 0)
    return model, data, output


@pytest.mark.parametrize("name", ["pendula", "humanoid"])
@pytest.mark.parametrize("nenv", [1, 4])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_smooth(name, nenv, dtype):
    _check(testing.model(name), nenv, dtype)


@pytest.mark.parametrize("nenv", [1, 4, 129])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_all_joints_branching_and_massless(nenv, dtype):
    mjm = mujoco.MjModel.from_xml_string(_TREE)
    assert set(mjm.jnt_type) == {0, 1, 2, 3}
    model, data, output = _check(mjm, nenv, dtype, boundary=True)
    massless = mjm.body("massless").id
    np.testing.assert_array_equal(output.subtree_com[:, massless], data.xipos[:, massless])
    assert mjm.body_subtreemass[mjm.body("massless_parent").id] > 0
    assert tables(model) is tables(model)
    assert leaves(model) is leaves(model)
    assert not leaves(model).flags.writeable
    for _, joints, bodies, roots, dofs in tables(model):
        assert all(not array.flags.writeable for array in (joints, bodies, roots, dofs))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("xml", ["<mujoco/>", "<mujoco><worldbody><body pos='1 2 3'/></worldbody></mujoco>"])
def test_zero_mass_and_zero_dofs(dtype, xml):
    _check(mujoco.MjModel.from_xml_string(xml), 4, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_subminimum_positive_mass(dtype):
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco><compiler fusestatic="false"/><worldbody>
      <body pos="2 3 4"><inertial pos="0.1 0.2 0.3" mass="1e-16" diaginertia="1e-18 2e-18 3e-18"/></body>
    </worldbody></mujoco>
    """)
    assert 0 < mjm.body_subtreemass[1] < mujoco.mjMINVAL
    _, data, output = _check(mjm, 4, dtype)
    np.testing.assert_array_equal(output.subtree_com, data.xipos)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_world_inertia_always_zero(dtype):
    mjm = mujoco.MjModel.from_xml_string(_TREE)
    mjm.body_mass[0] = 2
    mjm.body_inertia[0] = (0.2, 0.3, 0.4)
    mjm.body_subtreemass[0] += 2
    _check(mjm, 4, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_isolated_free_body_far_from_origin(dtype):
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body><freejoint/><geom type="box" size="0.1 0.2 0.3"/></body></worldbody></mujoco>
    """)
    _, data, output = _check(mjm, 4, dtype, far=True)
    if dtype == np.float32:
        np.testing.assert_array_equal(output.subtree_com[:, 1], data.xipos[:, 1])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_empty_environment_batch(dtype):
    model = loader.put_model(mujoco.MjModel.from_xml_string(_TREE)).cast(dtype)
    data = loader.make_data(model, 0, dtype=dtype)
    output = com_pos.run(model, data)
    for name, width in (("subtree_com", 3), ("cinert", 10), ("cdof", 6)):
        assert getattr(output, name).shape == (0, model.nv if name == "cdof" else model.nbody, width)
        assert getattr(output, name).dtype == np.dtype(dtype)


def test_unsupported_options_and_joint_type():
    model = loader.put_model(mujoco.MjModel.from_xml_string(_TREE))
    data = loader.make_data(model, 1)
    sleeping = replace(model, opt=replace(model.opt, enableflags=EnableBit.SLEEP))
    with pytest.raises(NotImplementedError, match="SLEEP"):
        com_pos.run(sleeping, data)
    arrays = dict(model.arrays)
    arrays["jnt_type"] = model.jnt_type.copy()
    arrays["jnt_type"][0] = 999
    with pytest.raises(NotImplementedError, match="joint type 999"):
        com_pos.run(replace(model, arrays=arrays), data)


MODELS = ("pendula", "humanoid")


@pytest.fixture
def stages(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, "com_pos", ("mj_kinematics",))


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
def test_binding():
    from neuron_sim.rigid.core.com_pos import kernel as com_pos

    assert com_pos.BINDING is numpy_ref.BINDING is BINDING


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize(("nenv", "group"), ((1, 1), (7, 2), (129, 1)))
def test_kernel_vs_reference(name, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference("com_pos", name, nenv, group, 340)


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding("com_pos", name)


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("group", (1, 4))
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity("com_pos", name, group) > 0


@pytest.mark.compiled
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
def test_compile(name):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles("com_pos", name) > 0


@pytest.mark.compiled
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
def test_compiled_program(name, tmp_path):
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled_support.fresh()
    model, data = _testing.fixture("com_pos", name, 7, 340)
    kernel = com_pos.build(model)
    expected = launcher.run_segment(model, data, "com_pos", device="reference")
    neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert neff
    got = {name: array[:data.nenv, 0] for name, array in zip(kernel.writes, outputs, strict=True)}
    want = {name: getattr(expected, name) for name in kernel.writes}
    _testing.assert_kernel_fields("com_pos", name, got, want)


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("jointed", (False, True))
def test_massless_subtree(jointed):
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from tests.support import kernel_contract_checks as _testing

    moving = '''<body><joint type="slide"/><geom size=".2"/>
                  <body pos=".2 .1 0"><joint type="ball"/><geom type="box" size=".1 .2 .3"/></body>
                </body>''' if jointed else ""
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>{moving}
        <body name="empty" pos="1 2 3"><body name="tip" pos="0 0 1"/></body>
        </worldbody></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    sources = testing.staged(mjm, testing.states(mjm, 3, 57), "mj_kinematics")
    data = loader.put_data(mjm, sources, model, np.float32)
    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        actual = com_pos.build(model).simulate(data)
    for body in ("empty", "tip"):
        index = mjm.body(body).id
        np.testing.assert_array_equal(actual.subtree_com[:, index], data.xipos[:, index])
    _testing.assert_kernel_fields("com_pos", "*", {name: getattr(actual, name) for name in BINDING.writes},
                                  {name: getattr(expected, name) for name in BINDING.writes})


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    if filename := os.environ.get("COM_POS_REPLAY"):
        return Path(filename)
    path = tmp_path_factory.mktemp("com_pos") / "pendula.npz"
    mjm = testing.model("pendula")
    poses = testing.staged(mjm, testing.states(mjm, 2, seed=29), "mj_kinematics")
    assert not np.array_equal(poses[0].qpos, poses[1].qpos)
    inputs = loader.put_data(mjm, poses, loader.put_model(mjm), np.float32)
    reference = testing.staged(mjm, poses, "mj_comPos")
    binary = np.empty(mujoco.mj_sizeModel(mjm), np.uint8)
    mujoco.mj_saveModel(mjm, buffer=binary)
    np.savez(path, mjb=binary, **{name: getattr(inputs, name) for name in BINDING.reads},
             **{name: np.stack([getattr(row, name) for row in reference]) for name in BINDING.writes})
    return path


def compiled(kernel, data, folder):
    compiler = compiled_support.fresh()
    chunks = {name: [] for name in BINDING.writes}
    for index, args in enumerate(kernel.batches(data)):
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder / f"batch{index}"),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(kernel.output_names, outputs, strict=True):
            shape = getattr(data, name).shape[1:]
            assert tile.shape == (128, 1, *shape), name
            chunks[name].append(tile[:, 0])
    return {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}


def check(actual, expected):
    testing.assert_fields(actual, expected, BINDING.segment, "pendula", np.float32)


def replay(packet, backend, order, folder):
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from tests.support import kernel_contract_checks as _testing

    with np.load(packet, allow_pickle=False) as archive:
        assert set(archive.files) == {"mjb", *BINDING.reads, *BINDING.writes}
        mjm = mujoco.MjModel.from_binary_path("pendula.mjb", {"pendula.mjb": archive["mjb"].tobytes()})
        model = loader.put_model(mjm)
        inputs = {name: archive[name][order] for name in BINDING.reads}
        expected = {name: archive[name][order] for name in BINDING.writes}
    data = loader.make_data(model, len(order), np.float32).replace(**inputs)
    kernel = com_pos.build(model, G=1)
    if backend == "nki":
        with _testing.simulator_only():
            output = kernel.simulate(data)
        actual = {name: getattr(output, name) for name in BINDING.writes}
    else:
        actual = compiled(kernel, data, folder)
    check(actual, expected)
    return actual, expected


@pytest.mark.parametrize("backend", [pytest.param("nki", marks=pytest.mark.simulator),
                                     pytest.param("compiled", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_frozen_replay(packet, backend, nenv, tmp_path):
    order = np.arange(nenv) % 2
    actual, expected = replay(packet, backend, order, tmp_path / "baseline")
    if nenv == 129:
        order[-1] = 1
        changed, _ = replay(packet, backend, order, tmp_path / "tail")
        for name in BINDING.writes:
            assert actual[name][:-1].tobytes() == changed[name][:-1].tobytes(), name
        assert any(not np.array_equal(actual[name][-1], changed[name][-1]) for name in BINDING.writes)
    if nenv == 7:
        for name, dst, src in (("subtree_com", (0, 1), (0, 2)), ("cdof", 0, 1)):
            wrong = actual[name].copy()
            wrong[dst] = actual[name][src]
            with pytest.raises(AssertionError, match=rf"^{name}: "):
                check({**actual, name: wrong}, expected)
