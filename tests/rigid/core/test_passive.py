# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/passive_test.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, C references and tolerance tables.
"""Passive forces against independent C snapshots, including cable extremes, then the kernel against the reference.

The kernel part covers single-launch passive forces, including lowered trn2 instruction simulation. The last part
replays the full passive segment from a frozen rest/displaced/moving triplet.
"""

from dataclasses import fields, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.core.passive import reference as passive
from neuron_sim.rigid.core.passive import reference as numpy_ref
from neuron_sim.rigid.core.passive import static
from neuron_sim.rigid.core.passive.static import BINDING, tables
from neuron_sim.runtime import launcher, loader
from neuron_sim.types import DisableBit, EnableBit
from tests.support import compiled
from tests.support import fixtures as testing


def _check(mjm, sources, dtype, model_name="*"):
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype)
    for name in passive.BINDING.writes:
        getattr(data, name).fill(np.inf)
    before = {field.name: getattr(data, field.name).copy() for field in fields(data)
              if isinstance(getattr(data, field.name), np.ndarray)}
    references = testing.staged(mjm, sources, "mj_passive")
    expected = {name: np.asarray([getattr(source, name) for source in references]).reshape(len(sources), mjm.nv)
                for name in passive.BINDING.writes}
    result = launcher.run_segment(model, data, "passive", device="reference")
    testing.assert_fields({name: getattr(result, name) for name in expected}, expected,
                          "passive", model_name, dtype)
    assert result is not data
    for name, original in before.items():
        np.testing.assert_array_equal(getattr(data, name), original)
        if name in expected:
            assert not np.shares_memory(getattr(result, name), getattr(data, name))
        else:
            assert getattr(result, name) is getattr(data, name)
    return model, data, result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 7])
@pytest.mark.parametrize("fluid", ["none", "density", "viscosity", "wind"])
def test_passive(dtype, nenv, fluid):
    mjm = testing.model("pendula")
    if fluid != "none":
        mjm.opt.density = .01
    if fluid in ("viscosity", "wind"):
        mjm.opt.viscosity = .02
    if fluid == "wind":
        mjm.opt.wind[:] = [.03, .04, .05]
    sources = testing.states(mjm, nenv, seed=42)
    for source in sources:
        source.ctrl[:] = [.1, -.1, .2, .3, -.4, .5, -.6, .1, -.2, .1, .2]
        mujoco.mj_step(mjm, source, 10)
    _check(mjm, testing.staged(mjm, sources, "mj_fwdPosition", "mj_fwdVelocity"), dtype, "pendula")


# Euler: the passive forces do not depend on the integrator, and implicitfast refuses damped slack cables
# when the Sim is made (test_implicitfast_damped_cable_is_refused_at_load).
_CABLE_XML = """
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <site name="a0"/><site name="a1" pos="0 1 0"/>
    <body pos="1 0 0"><joint name="j0" type="slide" axis="1 0 0"/>
      <geom size=".05"/><site name="s0"/></body>
    <body pos="1 1 0"><joint name="j1" type="slide" axis="1 0 0"/>
      <geom size=".05"/><site name="s1"/></body>
  </worldbody>
  <tendon>
    <spatial stiffness="100" damping="20" springlength="0 .9">
      <site site="a0"/><site site="s0"/></spatial>
    <spatial stiffness="50" damping="3" springlength="0 .9">
      <site site="a1"/><site site="s1"/></spatial>
    <spatial stiffness="100" damping="20" springlength="0 0">
      <site site="a1"/><site site="s1"/></spatial>
    <fixed stiffness="100" damping="20" springlength="0 .9">
      <joint joint="j1" coef="1"/></fixed>
  </tendon>
</mujoco>
"""


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("flag", [0, DisableBit.SPRING, DisableBit.DAMPER, DisableBit.SPRING | DisableBit.DAMPER])
def test_cable(dtype, flag):
    mjm = mujoco.MjModel.from_xml_string(_CABLE_XML)
    mjm.opt.disableflags = int(flag)
    sources = []
    for position, velocity in (([.02, .05], [-1, 2]), ([-.2, -.05], [3, -3]),
                               ([.02, .05], [1e10, -1e10]), ([.02, .05], [0, 0]),
                               ([-.1, -.1], [1, -1]), ([0, 1], [2, -2]), ([0, -.5], [0, 0])):
        source = mujoco.MjData(mjm)
        source.qpos[:] = position
        source.qvel[:] = velocity
        sources.append(source)
    model, data, _ = _check(mjm, testing.staged(mjm, sources, "mj_fwdPosition", "mj_fwdVelocity"), dtype)
    np.testing.assert_array_equal(tables(model)[1], [True, True, False, False])
    assert np.any(data.ten_velocity != 0)


def test_implicitfast_damped_cable_is_refused_at_load():
    import neuron_sim as ns
    from neuron_sim.errors import UnsupportedModelError
    from neuron_sim.types import IntegratorType

    implicit = _CABLE_XML.replace('<option gravity="0 0 0"/>', '<option gravity="0 0 0" integrator="implicitfast"/>')
    assert implicit != _CABLE_XML
    mjm = mujoco.MjModel.from_xml_string(implicit)
    with pytest.raises(NotImplementedError, match=r"^integrate_implicit: cable or plastic tendon damping \(tendon 0\)$"):
        loader.put_model(mjm)
    with pytest.raises(UnsupportedModelError, match="Euler") as caught:
        ns.Sim(implicit)
    assert str(caught.value).endswith("integrate_implicit: cable or plastic tendon damping (tendon 0)")
    # The integrator the Sim runs with is what is checked: an override to Euler loads the model, and an
    # override to implicitfast refuses the Euler model.
    assert loader.put_model(mjm, integrator=IntegratorType.EULER).opt.integrator == IntegratorType.EULER
    with pytest.raises(NotImplementedError, match="cable or plastic"):
        loader.put_model(mujoco.MjModel.from_xml_string(_CABLE_XML), integrator=IntegratorType.IMPLICITFAST)
    # An engine Model skips the loader; the rigid Options refuse it when they are attached.
    engine = loader.put_model(mujoco.MjModel.from_xml_string(_CABLE_XML))
    with pytest.raises(NotImplementedError, match="cable or plastic"):
        ns.Sim(engine, options=[ns.rigid.Options(integrator="implicitfast")])
    # Undamped cables add nothing to the damping derivative, and a disabled damper drops it: both load.
    mjm.opt.disableflags = int(DisableBit.DAMPER)
    loader.put_model(mjm)
    mjm.opt.disableflags = 0
    mjm.tendon_damping[0] = 0
    with pytest.raises(NotImplementedError, match=r"\(tendon 1\)$"):
        loader.put_model(mjm)
    mjm.tendon_damping[1] = 0
    loader.put_model(mjm)


_JOINT_XML = """
<mujoco>
  <option density=".7" viscosity=".03" wind=".2 -.1 .3"/>
  <default><joint stiffness="12" damping=".7"/></default>
  <worldbody>
    <body pos="0 0 1" quat="1 2 3 4" gravcomp="1"><freejoint/>
      <geom type="box" size=".1 .2 .3" mass="2"/>
      <body pos=".3 0 0" gravcomp=".4"><joint type="ball" actuatorgravcomp="true"/>
        <geom size=".1" mass="1"/></body>
      <body pos="0 .3 0"><joint type="slide" ref=".2" springref="-.1"/>
        <geom size=".1" mass="1"/></body>
    </body>
    <body pos="2 0 1" gravcomp=".6"><joint ref="20" springref="-10"/>
      <geom size=".2" mass="3"/></body>
  </worldbody>
</mujoco>
"""


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [0, 1, 7, 129])
@pytest.mark.parametrize("flag", [0, DisableBit.SPRING, DisableBit.DAMPER,
                                  DisableBit.SPRING | DisableBit.DAMPER, DisableBit.GRAVITY])
def test_joint_types_and_flags(dtype, nenv, flag):
    mjm = mujoco.MjModel.from_xml_string(_JOINT_XML)
    mjm.jnt_stiffness[0] = 3
    mjm.opt.disableflags = int(flag)
    sources = testing.states(mjm, nenv, seed=50)
    rng = np.random.default_rng(51)
    for source in sources:
        mujoco.mj_integratePos(mjm, source.qpos, rng.normal(size=mjm.nv), .7)
    sources = testing.staged(mjm, sources, "mj_fwdPosition", "mj_fwdVelocity")
    for source in sources:
        source.qpos[3:7] *= 2
        source.qpos[7:11] *= -3
    model, _, _ = _check(mjm, sources, dtype)
    cached = tables(model)
    assert tables(model) is cached
    for _, joints, qpos, dofs in cached[0]:
        for array in (joints, qpos, dofs):
            assert not array.flags.writeable
    assert not cached[1].flags.writeable and not cached[2].flags.writeable


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_reference_no_dofs(dtype):
    mjm = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=".1"/></worldbody></mujoco>')
    _check(mjm, testing.staged(mjm, testing.states(mjm, 3), "mj_fwdPosition", "mj_comVel"), dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_tendon_deadzone_and_empty_batch(dtype):
    mjm = mujoco.MjModel.from_xml_string(_CABLE_XML)
    mjm.tendon_lengthspring[:] = [.2, .6]
    sources = []
    for position in (-.5, .2, .4, .6, 1):
        source = mujoco.MjData(mjm)
        source.qpos[:] = [position, position]
        source.qvel[:] = [2, -3]
        sources.append(source)
    _check(mjm, testing.staged(mjm, sources, "mj_fwdPosition", "mj_fwdVelocity"), dtype)
    _check(mjm, [], dtype)


def test_tendon_springlength_lower_above_upper_is_refused():
    # MuJoCo's compiler refuses this range; an edited compiled model must not reach the passive forces,
    # where the devices would otherwise disagree on which end wins.
    import neuron_sim as ns
    from neuron_sim.errors import InvalidArgumentError

    mjm = mujoco.MjModel.from_xml_string(_CABLE_XML)
    clean = loader.put_model(mjm)
    data = loader.put_data(mjm, testing.states(mjm, 1), clean, np.float64)
    arrays = dict(clean.arrays)
    spring = np.array(arrays["tendon_lengthspring"])
    spring[0] = [.6, .2]
    arrays["tendon_lengthspring"] = spring
    model = replace(clean, arrays=arrays)
    with pytest.raises(InvalidArgumentError, match=r"tendon 0: springlength lower 0\.6 > upper 0\.2"):
        static.check_springlength(model)
    with pytest.raises(InvalidArgumentError, match="invalid springlength in tendon"):
        tables(model)
    with pytest.raises(InvalidArgumentError, match="springlength"):
        launcher.run_segment(model, data, "passive", device="reference")
    # The edited compiled model is refused when the Sim is made, not at the first step.
    mjm.tendon_lengthspring[0] = [.6, .2]
    with pytest.raises(InvalidArgumentError, match=r"tendon 0: springlength lower 0\.6 > upper 0\.2"):
        loader.check_supported(mjm)
    with pytest.raises(InvalidArgumentError, match="springlength"):
        loader.put_model(mjm)
    with pytest.raises(InvalidArgumentError, match="springlength"):
        ns.Sim(mjm)
    mjm.tendon_lengthspring[0] = [.2, .2]
    static.check_springlength(loader.put_model(mjm))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cable_deep_unloading(dtype):
    mjm = mujoco.MjModel.from_xml_string(_CABLE_XML)
    mjm.tendon_stiffness[0] = 1
    mjm.tendon_lengthspring[0, 1] = .5
    source = mujoco.MjData(mjm)
    source.qpos[:] = [.5, -.05]
    source.qvel[:] = [-175, 0]
    sources = testing.staged(mjm, [source], "mj_fwdPosition", "mj_fwdVelocity")
    model, data, _ = _check(mjm, sources, dtype)
    force, _, _ = passive.cable(model, data)
    reference = 1 / (1 + 3500.**2 + 3500. * np.sqrt(1 + 3500.**2))
    testing.assert_fields({"qfrc_spring": -force[:, :1]}, {"qfrc_spring": np.array([[reference]])},
                          "passive", dtype=dtype)
    assert force[0, 0] < 0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("disabled", [False, True])
def test_undamped_infinite_tendon_velocity(dtype, disabled):
    mjm = mujoco.MjModel.from_xml_string(_CABLE_XML)
    if disabled:
        mjm.opt.disableflags = int(DisableBit.DAMPER)
    else:
        mjm.tendon_damping[:] = 0
    sources = testing.staged(mjm, testing.states(mjm, 2), "mj_fwdPosition", "mj_fwdVelocity")
    for source, velocity in zip(sources, (np.inf, -np.inf), strict=True):
        source.ten_velocity[:] = velocity
    with np.errstate(all="raise"):
        _check(mjm, sources, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cable_tension_formula(dtype):
    stretch = np.array([1, 1, 1, 0, -1, 1, 1, 1], dtype=dtype)
    spring = np.array([2, 2, 2, 2, 2, 0, 1, 1], dtype=dtype)
    damper = np.array([-3, 0, 5, 5, 5, 5, -3500, 1e10], dtype=dtype)
    tension, derivative = passive.cable_tension(stretch, spring, damper)
    reference = []
    for extension, stiffness, damping in zip(stretch, spring, damper, strict=True):
        if extension <= 0 or stiffness <= 0:
            reference.append(0.)
        elif abs(float(damping) / stiffness) >= (4096 if dtype == np.float32 else 1e8) * (2 if damping > 0 else 1):
            reference.append(3. * stiffness if damping > 0 else 0.)
        else:
            gain = 2 if damping > 0 else 1
            scaled = float(damping) / (gain * float(stiffness))
            root = np.sqrt(1 + scaled**2)
            reference.append(float(stiffness) * (1 + gain * scaled / root) if damping > 0
                             else float(stiffness) / (root * (root - scaled)))
    testing.assert_fields({"qfrc_spring": tension}, {"qfrc_spring": np.array(reference)}, "passive", dtype=dtype)
    assert derivative.dtype == np.dtype(dtype)
    assert np.all(np.isfinite(derivative))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cable_overflow(dtype):
    spring = np.array([np.inf, np.inf, np.inf, np.inf, np.inf, 1, 1], dtype=dtype)
    damper = np.array([0, 10, -10, np.inf, -np.inf, np.inf, -np.inf], dtype=dtype)
    with np.errstate(all="raise"):
        tension, derivative = passive.cable_tension(np.ones_like(spring), spring, damper)
    np.testing.assert_array_equal(tension, [np.inf, np.inf, np.inf, np.inf, 0, 3, 0])
    np.testing.assert_array_equal(derivative, [1, 1, 1, 0, 0, 0, 0])
    mjm = mujoco.MjModel.from_xml_string(_CABLE_XML)
    sources = testing.staged(mjm, testing.states(mjm, 1), "mj_fwdPosition", "mj_fwdVelocity")
    model = loader.put_model(mjm).cast(dtype)
    model = replace(model, arrays={**model.arrays, "tendon_damping": np.full(mjm.ntendon, np.inf, dtype=dtype)})
    data = loader.put_data(mjm, sources, model, dtype)
    force, dtdv, iscable = passive.cable(model, data)
    assert not np.any(np.isnan(force[:, iscable]))
    np.testing.assert_array_equal(dtdv[:, iscable], 0)
    for flag in (0, DisableBit.DAMPER):
        model = replace(model, opt=replace(model.opt, disableflags=flag),
                        arrays={**model.arrays, "tendon_damping": np.full(mjm.ntendon, 20 if flag else 0, dtype=dtype)})
        for velocity in (np.inf, -np.inf):
            force, dtdv, _ = passive.cable(model, data.replace(ten_velocity=np.full_like(data.ten_velocity, velocity)))
            expected = -np.maximum(data.ten_length - model.tendon_lengthspring[:, 1], 0) * model.tendon_stiffness
            testing.assert_fields({"qfrc_spring": force[:, iscable]}, {"qfrc_spring": expected[:, iscable]},
                                  "passive", dtype=dtype)
            np.testing.assert_array_equal(dtdv[:, iscable], 0)


def test_binding_and_unsupported():
    assert passive.BINDING.segment == "passive"
    assert set(passive.BINDING.calls) == {"passive_fluid", "passive_gravcomp"}
    model = loader.put_model(testing.model("pendula"))
    data = loader.make_data(model, 1)
    sleeping = replace(model, opt=replace(model.opt, enableflags=EnableBit.SLEEP))
    with pytest.raises(NotImplementedError, match="SLEEP"):
        passive.run(sleeping, data)
    unsupported = replace(model, arrays={**model.arrays, "actuator_damping": np.ones(model.nactuator)})
    with pytest.raises(NotImplementedError, match="actuator_damping"):
        passive.run(unsupported, data)


MODELS = ("pendula", "humanoid", "constraints", "actuator")
STAGES = ("mj_fwdPosition", "mj_fwdVelocity")


@pytest.fixture
def stages(monkeypatch, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, "passive", STAGES)
    monkeypatch.chdir(tmp_path)


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
def test_binding():
    from neuron_sim.rigid.core.passive import kernel as passive

    assert passive.BINDING is static.BINDING is numpy_ref.BINDING


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.usefixtures("stages")
def test_kernel_no_dofs():
    from neuron_sim.rigid.core.passive import kernel as passive
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(mujoco.MjModel.from_xml_string("<mujoco/>"))
    kernel = passive.build(model)
    with _testing.simulator_only(launch=False):  # nv = 0: every written field is empty, no work
        actual = kernel.simulate(loader.make_data(model, 7, dtype=np.float32))
    for field in kernel.writes:
        assert getattr(actual, field).shape == (7, 0)
    assert kernel.compile()["seconds"] > 0


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize(("size", "group"), [(1, 1), (7, 4), (129, 1)])
def test_reference(name, size, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference("passive", name, size, group, 31)


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding("passive", name)


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("group", (1, 4))
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity("passive", name, group) > 0


@pytest.mark.compiled
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", MODELS)
def test_compiles(name):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles("passive", name) > 0


def _fixture(name, flags=0):
    from neuron_sim.rigid.core.passive import kernel as passive

    if name in ("cable", "joints"):
        mjm = mujoco.MjModel.from_xml_string(_CABLE_XML if name == "cable" else _JOINT_XML)
    else:
        mjm = testing.model(name)
    mjm.opt.disableflags |= int(flags)
    sources = testing.states(mjm, 7, 50)
    if name == "cable":
        for state, delta, speed in zip(sources, (.02, -.2, .02, .02, -.1, .01, .02),
                                       (-1., 3., 1e10, 0., 1., 2., -1e10), strict=True):
            state.qpos[:] = [delta, .05]
            state.qvel[:] = [speed, -speed]
    elif name == "joints":
        mjm.jnt_stiffness[0] = 3
        rng = np.random.default_rng(17)
        for state in sources:
            mujoco.mj_integratePos(mjm, state.qpos, rng.normal(size=mjm.nv), .7)
    sources = testing.staged(mjm, sources, *STAGES)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, sources, model, np.float32)
    if name == "joints":
        data.qpos[:, 3:7] *= 2
        data.qpos[:, 7:11] *= -3
    for field in passive.BINDING.writes:
        getattr(data, field).fill(np.nan)
    return model, data


def _compare(name, kernel, data, expected):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        result = kernel.simulate(data)
    want = {field: getattr(expected, field) for field in kernel.writes}
    got = {field: getattr(result, field) for field in kernel.writes}
    _testing.assert_kernel_fields("passive", name, got, want)
    return max(np.max(abs(got[field] - want[field])) for field in want)


@pytest.mark.simulator
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", ("cable", "joints"))
@pytest.mark.parametrize("flags", (0, DisableBit.SPRING, DisableBit.DAMPER, DisableBit.SPRING | DisableBit.DAMPER))
def test_switches(name, flags):
    from neuron_sim.rigid.core.passive import kernel as passive

    model, data = _fixture(name, flags)
    _compare(name, passive.build(model, 2), data, numpy_ref.run(model, data))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.usefixtures("stages")
@pytest.mark.parametrize("name", (*MODELS[:3], "actuator/arm21.xml", "actuator/arm26.xml",
                                  "actuator/general_dyntype.xml", "actuator/tendon_force_clamp.xml", "cable", "joints"))
def test_lowered(name, tmp_path):
    from neuron_sim.rigid.core.passive import kernel as passive
    from tests.support import kernel_contract_checks as _testing

    model, data = _fixture(name)
    kernel = passive.build(model)
    expected = numpy_ref.run(model, data)
    _compare(name, kernel, data, expected)
    compiler = compiled.fresh()
    neff, arrays = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                         artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert neff
    got = {field: array.reshape(-1, model.nv)[:data.nenv] for field, array in zip(kernel.writes, arrays, strict=True)}
    want = {field: getattr(expected, field) for field in kernel.writes}
    _testing.assert_kernel_fields("passive", name, got, want)


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    mjm = testing.model("pendula")
    joint = mjm.joint("joint2")
    sources = [mujoco.MjData(mjm) for _ in range(3)]
    for source in sources[1:]:
        source.qpos[joint.qposadr] += 0.5
    sources[2].qvel[joint.dofadr] = 1.0
    sources = testing.staged(mjm, sources, "mj_fwdPosition", "mj_fwdVelocity")
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, sources, model, np.float32)
    reference = numpy_ref.run(model, data)
    binary = np.empty(mujoco.mj_sizeModel(mjm), dtype=np.uint8)
    mujoco.mj_saveModel(mjm, buffer=binary)
    fields = {name: getattr(data, name) for name in BINDING.reads}
    fields.update({name: getattr(reference, name) for name in BINDING.writes})
    assert all(value.dtype == np.float32 for value in fields.values())
    path = tmp_path_factory.mktemp("passive") / "pendula.npz"
    np.savez(path, model_mjb=binary, **fields)
    return path


def restore(path, nenv):
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {"model_mjb", *BINDING.reads, *BINDING.writes}
        mjm = mujoco.MjModel.from_binary_path("pendula.mjb", {"pendula.mjb": archive["model_mjb"].tobytes()})
        model = loader.put_model(mjm).cast(np.float32)
        rows = np.arange(nenv) % len(archive["qpos"])
        inputs = {name: archive[name][rows] for name in BINDING.reads}
        expected = {name: archive[name][rows] for name in BINDING.writes}
    return model, loader.make_data(model, nenv, np.float32).replace(**inputs), expected


def test_frozen_witnesses(packet):
    _, data, expected = restore(packet, 3)
    spring, damper, total = (expected[name] for name in ("qfrc_spring", "qfrc_damper", "qfrc_passive"))
    np.testing.assert_array_equal(data.qvel[0], data.qvel[1])
    assert np.any(data.qpos[0] != data.qpos[1])
    np.testing.assert_array_equal(damper[0], damper[1])
    assert np.any(spring[0] != spring[1]) and np.any(total[0] != total[1])
    np.testing.assert_array_equal(data.qpos[1], data.qpos[2])
    assert not data.qvel[1].any() and data.qvel[2].any()
    np.testing.assert_array_equal(spring[1], spring[2])
    assert np.any(damper[1] != damper[2]) and np.any(total[1] != total[2])


@pytest.mark.simulator
@pytest.mark.parametrize(("backend", "nenv"), [("nki", 1), ("nki", 7), ("nki", 129),
                                               pytest.param("trn2", 129, marks=pytest.mark.compiled)])
def test_passive_sum_replay(packet, backend, nenv, tmp_path):
    from neuron_sim.rigid.core.passive import kernel as passive
    from tests.support import kernel_contract_checks as _testing

    model, data, expected = restore(packet, nenv)
    if backend == "nki":
        with _testing.simulator_only():
            result = passive.build(model, G=1).simulate(data)
        actual = {name: getattr(result, name) for name in BINDING.writes}
    else:
        kernel = passive.build(model, G=(nenv + 127) // 128)
        (inputs,) = kernel.batches(data)
        compiler = compiled.fresh()
        neff, outputs = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(tmp_path),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        actual = {name: tile.reshape(-1, model.nv)[:nenv] for name, tile in zip(kernel.writes, outputs, strict=True)}
    testing.assert_fields(actual, expected, BINDING.segment, "pendula", np.float32)
    if nenv >= 3:
        total = actual["qfrc_passive"].copy()
        moving = range(2, nenv, 3)[-1]
        total[moving] = total[moving - 1]
        with pytest.raises(AssertionError, match="^qfrc_passive: "):
            testing.assert_fields({**actual, "qfrc_passive": total}, expected, BINDING.segment, "pendula", np.float32)
