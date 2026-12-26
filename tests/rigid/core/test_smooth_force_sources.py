"""Static ownership and independent forward witnesses for smooth forces."""

from dataclasses import FrozenInstanceError, replace
from itertools import product

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader, plan
from neuron_sim.rigid.core import smooth_force_sources
from neuron_sim.rigid.core.acceleration import static as acceleration_contract
from neuron_sim.types import EnableBit, IntegratorType

MOTORS = '<actuator><motor joint="base" group="1" gear="2"/><motor joint="base" group="2"/></actuator>'
XML = """
<mujoco>
  <option gravity="0 0 -8"/>
  <default>
    <joint type="slide" axis="0 0 1" stiffness="4" damping="2"/>
    <geom type="sphere" size=".125" mass="1" contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <body><geom/></body>
    <body><joint name="base"/><geom/>
      <body gravcomp=".5"><joint name="tip" actuatorgravcomp="true"/><geom/></body>
    </body>
  </worldbody>
  {extras}
</mujoco>
"""


def compiled(extras=MOTORS):
    return mujoco.MjModel.from_xml_string(XML.format(extras=extras))


def check_sources(result, passive_on=True, drive=True, motor=True, tendon=False):
    expected = (
        ("qfrc_passive", ("passive",), 1, passive_on, ()),
        ("qfrc_bias", ("rne", "tendon_bias") if tendon else ("rne",), -1, True, ()),
        ("qfrc_applied", ("input",), 1, True, ()),
        ("qfrc_actuator", ("actuation",) if motor else (), 1, drive, ()),
        ("xfrc_applied", ("input",), 1, True, ("xipos", "subtree_com", "cdof")),
    )
    assert len(result.sources) == len(expected)
    for source, row in zip(result.sources, expected, strict=True):
        assert (source.field, source.producers, source.sign, source.enabled, source.projection_reads) == row
        assert (source.consumer, source.target) == ("acceleration", "qfrc_smooth")


@pytest.mark.parametrize("spring,damper,gravity,drive", tuple(product((True, False), repeat=4)))
def test_disable_matrix(spring, damper, gravity, drive):
    mjm = compiled()
    for name, enabled in (("SPRING", spring), ("DAMPER", damper), ("GRAVITY", gravity), ("ACTUATION", drive)):
        if not enabled:
            mjm.opt.disableflags |= getattr(mujoco.mjtDisableBit, "mjDSBL_" + name)
    mjm.opt.density = 1
    model = loader.put_model(mjm).cast(np.float32)
    result = smooth_force_sources.build(model)
    check_sources(result, spring or damper, drive)
    assert result.bias_gravity is gravity
    components = []
    if spring:
        components.append("qfrc_spring")
    if damper:
        components.append("qfrc_damper")
    if components:
        if gravity:
            components.append("qfrc_gravcomp")
        components.append("qfrc_fluid")
    assert result.passive_components == tuple(components)
    assert result.passive_gravcomp_dofs == ((0,) if components and gravity else ())
    assert result.actuator_gravcomp_dofs == ((1,) if components and gravity and drive else ())
    assert result.actuator_ids == ((0, 1) if drive else ())
    assert result.projection_pairs == ((2, 0), (3, 0), (3, 1))


@pytest.mark.simulator
@pytest.mark.parametrize("extras", [MOTORS, ""])
def test_production_bindings(extras):
    from neuron_sim.rigid.core.acceleration import kernel as acceleration
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from neuron_sim.rigid.core.passive import kernel as passive
    from neuron_sim.rigid.core.rne import kernel as rne
    model = loader.put_model(compiled(extras))
    result = smooth_force_sources.build(model)
    check_sources(result, drive=bool(extras), motor=bool(extras))
    steps = plan.build_plan(model, through="acceleration").steps
    segments = [step.name for step in steps if step.kind == "segment"]
    assert segments[-1] == "acceleration"
    kernel = acceleration.build(model)
    assert tuple(source.field for source in result.sources) == kernel.reads[:5]
    assert result.sources[-1].projection_reads == kernel.reads[5:8]
    assert kernel.writes == ("qfrc_smooth", "qacc_smooth")
    outputs = passive.build(model).writes
    assert outputs == ("qfrc_spring", "qfrc_damper", "qfrc_gravcomp", "qfrc_fluid", "qfrc_passive")
    assert result.passive_components == outputs[:3]
    assert result.actuator_gravcomp_dofs == ((1,) if extras else ())
    for module in (passive, rne, actuation):
        binding = module.BINDING
        produced = [source.field for source in result.sources if binding.segment in source.producers]
        assert segments.count(binding.segment) == len(produced)
        if binding.segment not in segments:
            assert module is actuation and not extras
        else:
            assert produced == [name for name in binding.writes if name in kernel.reads]


@pytest.mark.parametrize("ctrl,applied,wrench", tuple(product((0, 1), repeat=3)))
def test_shared_dof_forward(ctrl, applied, wrench):
    mjm = compiled()
    model = loader.put_model(mjm)
    result = smooth_force_sources.build(model)
    data = mujoco.MjData(mjm)
    data.qpos[:] = [.25, -.5]
    data.qvel[:] = [.5, .25]
    data.ctrl[:] = [2 * ctrl, -ctrl]
    data.qfrc_applied[:] = [7 * applied, -3 * applied]
    data.xfrc_applied[:, 2] = np.array([64, 32, 2, 5]) * wrench
    mujoco.mj_forward(mjm, data)
    np.testing.assert_array_equal(data.qfrc_actuator, [3 * ctrl, 4])
    np.testing.assert_array_equal(data.qfrc_passive, [2, 1.5])
    total = np.zeros(2)
    for source in result.sources:
        if not source.enabled:
            continue
        if source.projection_reads:
            for body, dof in result.projection_pairs:
                total[dof] += source.sign * data.xfrc_applied[body, 2]
        else:
            total += source.sign * getattr(data, source.field)
    np.testing.assert_array_equal(total, data.qfrc_smooth)
    assert smooth_force_sources.build(model) is result


@pytest.mark.parametrize("disabled,ids", [(2, (1,)), (4, (0,)), (6, ())])
def test_group_mask_preserves_actuator_compensation(disabled, ids):
    mjm = compiled()
    mjm.opt.disableactuator = disabled
    result = smooth_force_sources.build(loader.put_model(mjm))
    check_sources(result)
    assert result.actuator_ids == ids
    assert result.actuator_gravcomp_dofs == (1,)


def test_tendon_updates_bias_once():
    tendon = '<tendon><fixed armature=".5"><joint joint="base" coef="1"/></fixed></tendon>'
    result = smooth_force_sources.build(loader.put_model(compiled(tendon + MOTORS)))
    check_sources(result, tendon=True)


def test_no_gravity_vector():
    mjm = compiled()
    mjm.opt.gravity[:] = 0
    mjm.opt.viscosity = .5
    result = smooth_force_sources.build(loader.put_model(mjm))
    check_sources(result)
    assert not result.bias_gravity
    assert result.passive_components == ("qfrc_spring", "qfrc_damper", "qfrc_fluid")
    assert result.passive_gravcomp_dofs == result.actuator_gravcomp_dofs == ()


def test_world_only():
    result = smooth_force_sources.build(loader.put_model(loader.compile_source("<mujoco/>")))
    assert not any(source.enabled for source in result.sources)
    assert result.projection_pairs == result.passive_components == ()


def test_torque_and_force_share_one_projection():
    mjm = loader.compile_source('''<mujoco><worldbody><body>
        <joint axis="0 0 1"/><geom type="sphere" size=".125" mass="1" pos="2 0 0"/>
        </body></worldbody></mujoco>''')
    result = smooth_force_sources.build(loader.put_model(mjm))
    check_sources(result, drive=False, motor=False)
    assert result.projection_pairs == ((1, 0),)
    data = mujoco.MjData(mjm)
    data.xfrc_applied[1] = [0, 3, 0, 0, 0, -4]
    mujoco.mj_forward(mjm, data)
    source = result.sources[-1]
    np.testing.assert_array_equal(data.qfrc_smooth, [source.sign * (2 * 3 - 4)])


@pytest.mark.parametrize("extra", ["qfrc_passive", "qfrc_spring", "qfrc_gravcomp"])
def test_reject_double_consumption(monkeypatch, extra):
    binding = acceleration_contract.BINDING
    monkeypatch.setattr(acceleration_contract, "BINDING", replace(binding, reads=(*binding.reads, extra)))
    with pytest.raises(ValueError, match="exactly once"):
        smooth_force_sources.build(loader.put_model(compiled()))


def test_immutable():
    result = smooth_force_sources.build(loader.put_model(compiled()))
    with pytest.raises(FrozenInstanceError):
        result.sources[1].sign = 1
    with pytest.raises(FrozenInstanceError):
        result.sources = ()


@pytest.mark.parametrize("option,value", [("enableflags", EnableBit.SLEEP), ("integrator", IntegratorType.DISCRETE)])
def test_unsupported_acceleration(option, value):
    model = loader.put_model(compiled())
    model = replace(model, opt=replace(model.opt, **{option: value}))
    with pytest.raises(NotImplementedError):
        smooth_force_sources.build(model)
