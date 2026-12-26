"""Inertia-box fluid forces compared with independent MuJoCo C snapshots, then the kernel against the reference.

The kernel part exercises fluid-enabled models through the shared kernel checks and trn2 BIR simulator.
"""

from dataclasses import fields, replace

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.core.passive_fluid import reference as passive_fluid
from neuron_sim.rigid.core.passive_fluid import reference as numpy_ref
from neuron_sim.rigid.core.passive_fluid import static
from neuron_sim.rigid.core.passive_fluid.static import inertia_boxes
from neuron_sim.runtime import launcher, loader
from neuron_sim.types import DisableBit, EnableBit
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing


@pytest.fixture(autouse=True)
def _isolate_mujoco_logs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def _check(mjm, sources, dtype, model_name="*"):
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype)
    data.qfrc_fluid.fill(123)
    before = {field.name: getattr(data, field.name).copy() for field in fields(data)
              if isinstance(getattr(data, field.name), np.ndarray)}
    references = testing.staged(mjm, sources, "mj_passive")
    expected = np.asarray([source.qfrc_fluid for source in references]).reshape(len(sources), mjm.nv)
    result = launcher.run_segment(model, data, "passive_fluid", device="reference")
    testing.assert_fields({"qfrc_fluid": result.qfrc_fluid}, {"qfrc_fluid": expected},
                          "passive", model_name, dtype)
    assert result is not data
    assert not np.shares_memory(result.qfrc_fluid, data.qfrc_fluid)
    for name, original in before.items():
        np.testing.assert_array_equal(getattr(data, name), original)
        if name != "qfrc_fluid":
            assert getattr(result, name) is getattr(data, name)
    return model, result, expected


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 7])
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
@pytest.mark.parametrize("fluid", ["none", "density", "viscosity", "combined", "wind_only", "wind_at_rest"])
def test_public_models(dtype, nenv, name, fluid):
    mjm = testing.model(name)
    mjm.opt.density = 0.01 if fluid in ("density", "combined", "wind_at_rest") else 0
    mjm.opt.viscosity = 0.02 if fluid in ("viscosity", "combined", "wind_at_rest") else 0
    mjm.opt.wind[:] = [0.3, -0.4, 0.5] if fluid in ("combined", "wind_only", "wind_at_rest") else 0
    sources = testing.states(mjm, nenv, seed=19)
    rng = np.random.default_rng(20)
    for source in sources:
        mujoco.mj_integratePos(mjm, source.qpos, rng.normal(size=mjm.nv), 0.5)
        if fluid == "wind_at_rest":
            source.qvel[:] = 0
    sources = testing.staged(mjm, sources, "mj_fwdPosition", "mj_comVel")
    _, result, expected = _check(mjm, sources, dtype, name)
    if fluid in ("none", "wind_only"):
        np.testing.assert_array_equal(result.qfrc_fluid, np.zeros_like(expected))
    else:
        assert np.any(expected != 0)


_BRANCHES = """
<mujoco>
  <option density="1.2" viscosity=".07" wind=".4 -.3 .2"/>
  <worldbody>
    <body pos=".2 -.4 .7" quat="1 2 3 4"><freejoint/>
      <geom type="box" size=".1 .2 .3" mass="2" pos=".3 -.1 .2" quat="2 3 1 4"/>
      <body pos=".5 .3 .2"><joint type="ball"/>
        <geom type="capsule" size=".1 .4" mass="3" pos="-.2 .3 .1"/>
        <body pos=".2 .1 .3"><geom size=".2" mass=".8"/></body>
      </body>
      <body pos="-.3 .2 .1"><joint axis="1 2 3"/><geom size=".1"/></body>
    </body>
    <body pos="2 0 0"><joint type="slide" axis="1 1 1"/><geom size=".2" mass="4"/></body>
    <body mocap="true" pos="4 0 0"><geom size=".1"/></body>
  </worldbody>
</mujoco>
"""


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [0, 1, 7, 129])
def test_branches_frames_and_cache(dtype, nenv):
    mjm = mujoco.MjModel.from_xml_string(_BRANCHES)
    sources = testing.staged(mjm, testing.states(mjm, nenv, seed=49), "mj_fwdPosition", "mj_comVel")
    model, _, _ = _check(mjm, sources, dtype)
    properties = inertia_boxes(model)
    assert inertia_boxes(model) is properties
    bodies, box = properties
    assert bodies.dtype == np.int32
    assert box.dtype == np.dtype(dtype)
    assert not bodies.flags.writeable and not box.flags.writeable
    np.testing.assert_array_equal(bodies, np.flatnonzero(mjm.body_mass >= mujoco.mjMINVAL))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("case", ["passive_disabled", "spring_disabled", "damper_disabled", "zero_velocity",
                                  "tiny_mass", "threshold_mass", "no_mass", "clamped_inertia",
                                  "negative_viscosity", "negative_density", "negative_both"])
def test_c_boundaries(dtype, case):
    mjm = mujoco.MjModel.from_xml_string(_BRANCHES)
    if case == "passive_disabled":
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_SPRING | mujoco.mjtDisableBit.mjDSBL_DAMPER
    elif case == "spring_disabled":
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_SPRING
    elif case == "damper_disabled":
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_DAMPER
    elif case == "tiny_mass":
        mjm.body_mass[1:4] = [0, 0.5e-15, 2e-15]
        mjm.body_inertia[1:4] = 1e-17
    elif case == "threshold_mass":
        mjm.body_mass[1:] = mujoco.mjMINVAL
        mjm.body_inertia[1:] = mujoco.mjMINVAL
    elif case == "no_mass":
        mjm.body_mass[:] = 0
    elif case == "clamped_inertia":
        mjm.body_inertia[1] = [1e-20, 1e-20, 1e-20]
    elif case == "negative_viscosity":
        mjm.opt.viscosity = -0.02
    elif case == "negative_density":
        mjm.opt.density = -0.03
    elif case == "negative_both":
        mjm.opt.density = -0.03
        mjm.opt.viscosity = -0.02
    sources = testing.states(mjm, 3, seed=11)
    if case == "zero_velocity":
        mjm.opt.wind[:] = 0
        for source in sources:
            source.qvel[:] = 0
    sources = testing.staged(mjm, sources, "mj_fwdPosition", "mj_comVel")
    _, result, expected = _check(mjm, sources, dtype)
    if case in ("passive_disabled", "zero_velocity", "no_mass", "negative_both"):
        np.testing.assert_array_equal(result.qfrc_fluid, np.zeros_like(expected))
    else:
        assert np.any(expected != 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("xml", ['<mujoco/>', '''<mujoco><option density="1" viscosity=".1"/>
  <worldbody><body><geom size=".2"/></body></worldbody></mujoco>'''])
def test_no_dofs(dtype, xml):
    mjm = mujoco.MjModel.from_xml_string(xml)
    sources = testing.staged(mjm, testing.states(mjm, 3), "mj_fwdPosition", "mj_comVel")
    _check(mjm, sources, dtype)


@pytest.mark.parametrize("active", [False, True])
def test_ellipsoid_rejected(active):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><freejoint/>
      <geom type="ellipsoid" size=".1 .2 .3" fluidshape="ellipsoid"/>
      </body></worldbody></mujoco>''')
    mjm.opt.density = float(active)
    with pytest.raises(NotImplementedError, match="geom_fluid ellipsoid"):
        loader.put_model(mjm)
    mjm.geom_fluid[:, 0] = 0
    model = loader.put_model(mjm)
    fluid = model.geom_fluid.copy()
    fluid[:, 0] = 1
    model = replace(model, arrays={**model.arrays, "geom_fluid": fluid})
    with pytest.raises(NotImplementedError, match="geom_fluid ellipsoid"):
        passive_fluid.run(model, loader.make_data(model, 1))


def test_binding_and_sleep_rejected():
    assert passive_fluid.BINDING.segment == "passive_fluid"
    assert set(passive_fluid.BINDING.reads) == {"xipos", "ximat", "cvel", "subtree_com", "cdof"}
    assert passive_fluid.BINDING.writes == ("qfrc_fluid",)
    model = loader.put_model(testing.model("pendula"))
    model = replace(model, opt=replace(model.opt, enableflags=EnableBit.SLEEP))
    with pytest.raises(NotImplementedError, match="enableflags SLEEP"):
        passive_fluid.run(model, loader.make_data(model, 1))


SEGMENT = "passive_fluid"


@pytest.fixture
def fluid(monkeypatch, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.chdir(tmp_path)
    original = testing.model

    def enabled(name):
        model = original(name)
        model.opt.density = 1.2
        model.opt.viscosity = 0.07
        model.opt.wind[:] = [0.4, -0.3, 0.2]
        return model

    compare = _testing.assert_kernel_fields

    def compare_fluid(segment, name, got, want):
        assert segment == SEGMENT
        compare("passive", name, got, want)

    monkeypatch.setattr(testing, "model", enabled)
    monkeypatch.setitem(_testing.STAGES, SEGMENT, ("mj_fwdPosition", "mj_comVel"))
    monkeypatch.setattr(_testing, "assert_kernel_fields", compare_fluid)


@pytest.mark.simulator
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
@pytest.mark.parametrize(("nenv", "group"), [(1, 1), (7, 2), (129, 1)])
def test_against_reference(fluid, name, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, name, nenv, group, 340)


@pytest.mark.simulator
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
def test_padding(fluid, name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, name)


@pytest.mark.simulator
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
@pytest.mark.parametrize("group", [1, 4])
def test_capacity(fluid, name, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity(SEGMENT, name, group) > 0


@pytest.mark.compiled
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
def test_compile(fluid, name):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, name) > 0


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
@pytest.mark.parametrize(("active", "group"), [(True, 1), (True, 4), (False, 1)])
def test_compiled(fluid, name, active, group, tmp_path):
    from neuron_sim.rigid.core.passive_fluid import kernel as passive_fluid
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model(name)
    if not active:
        mjm.opt.density = mjm.opt.viscosity = 0
    sources = testing.staged(mjm, testing.states(mjm, 7, 19), "mj_fwdPosition", "mj_comVel", "mj_passive")
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, sources, model, np.float32)
    expected = np.asarray([source.qfrc_fluid for source in sources], dtype=np.float32)
    data.qfrc_fluid.fill(13)
    kernel = passive_fluid.build(model, group)
    if active:
        assert np.any(expected)
    else:
        assert kernel.input_names == ()
        assert kernel.instructions == {"Tensor": 0, "Vector": 1, "Scalar": 0, "GpSimd": 0, "DMA": 1}
    with _testing.simulator_only():
        simulated = launcher.run_segment(model, data, SEGMENT, device="sim").qfrc_fluid
    compiler = compiled_support.fresh()
    folder = tmp_path / "artifacts"
    folder.mkdir()
    neff, compiled = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)), artifacts_dir=str(folder),
                                           simulate_compiled=True)
    assert neff is not None
    for result in (simulated, compiled.reshape(-1, model.nv)[:data.nenv]):
        _testing.assert_kernel_fields(SEGMENT, name, {"qfrc_fluid": result}, {"qfrc_fluid": expected})
        if not active:
            np.testing.assert_array_equal(result, 0)


@pytest.mark.simulator
def test_binding():
    from neuron_sim.rigid.core.passive_fluid import kernel as passive_fluid

    assert passive_fluid.BINDING is numpy_ref.BINDING is static.BINDING


@pytest.mark.simulator
@pytest.mark.parametrize(("density", "viscosity", "disabled"), [(0, 1, False), (1, 0, False), (1, 1, True)])
def test_specializations(fluid, density, viscosity, disabled):
    from neuron_sim.rigid.core.passive_fluid import kernel as passive_fluid
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model("pendula")
    mjm.opt.density, mjm.opt.viscosity = density, viscosity
    mjm.opt.wind[:] = 0
    if disabled:
        mjm.opt.disableflags |= int(DisableBit.SPRING | DisableBit.DAMPER)
    sources = testing.staged(mjm, testing.states(mjm, 3, 70), "mj_fwdPosition", "mj_comVel")
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, sources, model, np.float32)
    expected = numpy_ref.run(model.cast(np.float32), data).qfrc_fluid
    assert bool(np.any(expected)) != disabled
    with _testing.simulator_only():
        result = passive_fluid.build(model).simulate(data)
    _testing.assert_kernel_fields(SEGMENT, "pendula", {"qfrc_fluid": result.qfrc_fluid}, {"qfrc_fluid": expected})
