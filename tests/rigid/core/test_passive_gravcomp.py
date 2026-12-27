# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/passive_test.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Gravity compensation compared against independent MuJoCo C snapshots, then the kernel against the reference.
"""

from dataclasses import fields, replace

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.core.passive_gravcomp import reference as passive_gravcomp
from neuron_sim.rigid.core.passive_gravcomp import reference as numpy_ref
from neuron_sim.rigid.core.passive_gravcomp import static
from neuron_sim.rigid.core.passive_gravcomp.static import body_ids
from neuron_sim.runtime import launcher, loader
from neuron_sim.types import EnableBit
from tests.support import compiled
from tests.support import fixtures as testing


def _check(mjm, sources, dtype, model_name="*"):
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype)
    data.qfrc_gravcomp.fill(123)
    before = {field.name: getattr(data, field.name).copy() for field in fields(data)
              if isinstance(getattr(data, field.name), np.ndarray)}
    references = testing.staged(mjm, sources, "mj_passive")
    expected = np.asarray([source.qfrc_gravcomp for source in references]).reshape(len(sources), mjm.nv)
    result = launcher.run_segment(model, data, "passive_gravcomp", device="reference")
    testing.assert_fields({"qfrc_gravcomp": result.qfrc_gravcomp}, {"qfrc_gravcomp": expected},
                          "passive_gravcomp", model_name, dtype)
    assert result is not data
    assert not np.shares_memory(result.qfrc_gravcomp, data.qfrc_gravcomp)
    for name, original in before.items():
        np.testing.assert_array_equal(getattr(data, name), original)
        if name != "qfrc_gravcomp":
            assert getattr(result, name) is getattr(data, name)
    return model, result, expected


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 7])
@pytest.mark.parametrize("fluid", ["none", "density", "viscosity", "wind"])
def test_passive_pendula(dtype, nenv, fluid):
    mjm = testing.model("pendula")
    if fluid != "none":
        mjm.opt.density = 0.01
    if fluid in ("viscosity", "wind"):
        mjm.opt.viscosity = 0.02
    if fluid == "wind":
        mjm.opt.wind[:] = [0.03, 0.04, 0.05]
    sources = testing.states(mjm, nenv, seed=18)
    for source in sources:
        mujoco.mj_step(mjm, source, 10)
        mujoco.mj_forward(mjm, source)
    _, _, expected = _check(mjm, sources, dtype, "pendula")
    assert np.any(expected != 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("case", ["gravity_disabled", "zero_gravity", "no_gravcomp", "passive_disabled",
                                  "spring_disabled", "damper_disabled", "actuator_gravcomp"])
def test_options(dtype, case):
    mjm = testing.model("pendula")
    if case == "gravity_disabled":
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_GRAVITY
    elif case == "zero_gravity":
        mjm.opt.gravity[:] = 0
    elif case == "no_gravcomp":
        mjm.body_gravcomp[:] = 0
    elif case == "passive_disabled":
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_SPRING | mujoco.mjtDisableBit.mjDSBL_DAMPER
    elif case == "spring_disabled":
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_SPRING
    elif case == "damper_disabled":
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_DAMPER
    else:
        mjm.jnt_actgravcomp[:] = 1
    sources = testing.staged(mjm, testing.states(mjm, 3, seed=62), "mj_fwdPosition", "mj_comVel")
    _, result, expected = _check(mjm, sources, dtype, "pendula")
    if case in ("gravity_disabled", "zero_gravity", "no_gravcomp", "passive_disabled"):
        np.testing.assert_array_equal(result.qfrc_gravcomp, np.zeros_like(expected))
    else:
        assert np.any(expected != 0)


_BRANCHES = """
<mujoco>
  <option gravity="1.2 -2.3 -8.7"/>
  <worldbody>
    <body gravcomp="0.4"><freejoint/><geom size=".1" mass="2" pos=".1 .2 .3"/>
      <body pos=".3 .2 .1" gravcomp="1.5"><joint type="ball"/>
        <geom size=".1" mass="3" pos=".2 -.1 .1"/>
        <body pos=".1 .2 .3" gravcomp="0.7"><geom size=".1" mass=".8"/></body>
      </body>
      <body pos="-.2 .3 .1"><joint type="hinge" axis="1 2 3"/><geom size=".1"/></body>
    </body>
    <body pos="2 0 0" gravcomp="1"><joint type="slide" axis="1 1 1"/><geom size=".2" mass="4"/></body>
  </worldbody>
</mujoco>
"""


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [0, 1, 7])
def test_branches_and_static_cache(dtype, nenv):
    mjm = mujoco.MjModel.from_xml_string(_BRANCHES)
    sources = testing.states(mjm, nenv, seed=152)
    rng = np.random.default_rng(153)
    for source in sources:
        mujoco.mj_integratePos(mjm, source.qpos, rng.normal(size=mjm.nv), 0.7)
    sources = testing.staged(mjm, sources, "mj_fwdPosition", "mj_comVel")
    model, _, _ = _check(mjm, sources, dtype)
    selected = body_ids(model)
    assert body_ids(model) is selected
    assert selected.dtype == np.int32
    assert not selected.flags.writeable
    expected = [body for body in range(1, mjm.nbody) if mjm.body_gravcomp[body] != 0]
    np.testing.assert_array_equal(selected, expected)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_no_dofs(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body gravcomp="1">
      <geom size=".1"/></body></worldbody></mujoco>''')
    sources = testing.staged(mjm, testing.states(mjm, 3), "mj_fwdPosition", "mj_comVel")
    _check(mjm, sources, dtype)


def test_binding_and_sleep_rejection():
    assert passive_gravcomp.BINDING.segment == "passive_gravcomp"
    assert set(passive_gravcomp.BINDING.reads) == {"xipos", "cdof", "subtree_com"}
    assert passive_gravcomp.BINDING.writes == ("qfrc_gravcomp",)
    model = loader.put_model(testing.model("pendula"))
    model = replace(model, opt=replace(model.opt, enableflags=EnableBit.SLEEP))
    with pytest.raises(NotImplementedError, match="enableflags SLEEP"):
        passive_gravcomp.run(model, loader.make_data(model, 1))


SEGMENT = "passive_gravcomp"
STAGES = ("mj_fwdPosition", "mj_comVel")


@pytest.fixture
def stages(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, SEGMENT, STAGES)


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
def test_binding():
    from neuron_sim.rigid.core.passive_gravcomp import kernel as passive_gravcomp

    assert passive_gravcomp.BINDING is numpy_ref.BINDING is static.BINDING


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize(("nenv", "group"), [(1, 1), (7, 4), (129, 1)])
def test_kernel_vs_reference(nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, "pendula", nenv, group, 118)


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, "pendula")


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("group", [1, 4])
def test_capacity(group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity(SEGMENT, "pendula", group) > 0


@pytest.mark.compiled
@pytest.mark.usefixtures("stages")
def test_compile():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, "pendula") > 0


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.usefixtures("stages")
def test_compiled_program(tmp_path):
    from neuron_sim.rigid.core.passive_gravcomp import kernel as passive_gravcomp
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled.fresh()
    model, data = _testing.fixture(SEGMENT, "pendula", 7, 118)
    kernel = passive_gravcomp.build(model)
    neff, output = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                         artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert neff
    expected = launcher.run_segment(model, data, SEGMENT, device="reference").qfrc_gravcomp
    assert np.any(expected)
    for _label, actual in (("compiled", output[:data.nenv, 0]), ("sim", kernel.simulate(data).qfrc_gravcomp)):
        _testing.assert_kernel_fields(SEGMENT, "pendula", {"qfrc_gravcomp": actual}, {"qfrc_gravcomp": expected})


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("case", ["no_gravcomp", "gravity_disabled", "passive_disabled", "zero_gravity", "no_dofs"])
def test_zero_only(case):
    from neuron_sim.rigid.core.passive_gravcomp import kernel as passive_gravcomp
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model("pendula")
    if case == "no_gravcomp":
        mjm.body_gravcomp[:] = 0
    elif case == "gravity_disabled":
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_GRAVITY
    elif case == "passive_disabled":
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_SPRING | mujoco.mjtDisableBit.mjDSBL_DAMPER
    elif case == "zero_gravity":
        mjm.opt.gravity[:] = 0
    else:
        mjm = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body gravcomp="1"><geom size=".1"/>'
                                             '</body></worldbody></mujoco>')
    model = loader.put_model(mjm)
    data = loader.make_data(model, 7, dtype=np.float32)
    data = data.replace(qfrc_gravcomp=np.full_like(data.qfrc_gravcomp, np.nan))
    with _testing.simulator_only(launch=case != "no_dofs"):  # nv = 0: qfrc_gravcomp is empty, no work
        kernel = passive_gravcomp.build(model)
        assert kernel.instructions["DMA"] == kernel.instructions["Vector"] == 1
        actual = kernel.simulate(data).qfrc_gravcomp
    np.testing.assert_array_equal(actual, np.zeros_like(data.qfrc_gravcomp))
