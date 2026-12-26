# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Joint equalities compared with MuJoCo C, including intentionally stale rows."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.constraint.core.constraint_equality_joint import reference as numpy_ref
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.core.constraint_equality_joint import reference as segment

SEGMENT = "constraint_equality_joint"


@pytest.mark.simulator
@pytest.mark.parametrize(("nenv", "group"), [(1, 1), (128, 1), (256, 2)])
def test_kernel_constraints(nenv, group):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_equality_joint import kernel

    assert kernel.BINDING is numpy_ref.BINDING
    _testing.check_against_reference(SEGMENT, "constraints", nenv, group, 7)


@pytest.mark.simulator
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, "constraints")


@pytest.mark.simulator
@pytest.mark.parametrize("paired", [False, True])
def test_stale_rows_and_polynomial(paired):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_equality_joint import kernel

    extra = '<joint joint1="b" joint2="a" polycoef="-.5 .25 2 -3 4"/>' if paired else ''
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><compiler angle="radian"/><worldbody>
      <body><joint name="a" ref=".25"/><geom size=".1"/></body>
      <body><joint name="b" type="slide" ref="-.5" frictionloss=".2"/><geom size=".2"/></body>
      </worldbody><equality><joint joint1="a" polycoef=".75 8 7 6 5"/>{extra}</equality></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.make_data(model, 7, dtype=np.float32)
    data.qpos[:, 0] = np.linspace(-.8, .9, data.nenv)
    data.eq_active[:] = True
    data.eq_active[::2, 0] = False
    if paired:
        data.eq_active[1::3, 1] = False
    for name in kernel.BINDING.writes:
        getattr(data, name).fill(7)
    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        got = kernel.build(model, 4).simulate(data)
    fields = kernel.BINDING.writes
    _testing.assert_kernel_fields(SEGMENT, "*", {name: getattr(got, name) for name in fields},
                                 {name: getattr(expected, name) for name in fields})
    for name in fields:
        assert np.all(getattr(data, name) == getattr(data, name).dtype.type(7))


@pytest.mark.simulator
def test_empty_family():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_equality_joint import kernel

    model, data = _testing.fixture(SEGMENT, "pendula", 1, 7)
    with _testing.simulator_only():
        assert kernel.build(model).simulate(data) is data


@pytest.mark.compiled
def test_compiles_and_fits():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, "constraints") > 0
    for group in (1, 4):
        assert _testing.check_capacity(SEGMENT, "constraints", group) > 0


@pytest.mark.simulator
def test_oversize_group():
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_equality_joint import kernel

    model, _ = _testing.fixture(SEGMENT, "constraints", 1, 7)
    with pytest.raises(_conv.CapacityError, match=rf"nv={model.nv}.*G=1024.*{_conv.CAPACITY}"):
        kernel.build(model, 1024)


@pytest.mark.compiled
def test_compiled_program(tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_equality_joint import kernel
    from tests.support.compiled import fresh

    compiler = fresh()
    model, data = _testing.fixture(SEGMENT, "constraints", 7, 7)
    compiled = kernel.build(model)
    expected = numpy_ref.run(model.cast(np.float32), data)
    neff, outputs = compiler.compile_trn2(compiled.function, *next(compiled.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert neff is not None
    want = {name: getattr(expected, name)[:, compiled.rows] for name in compiled.writes}
    raw_active = outputs[compiled.writes.index("efc_active")][:data.nenv].reshape(want["efc_active"].shape)
    np.testing.assert_array_equal(raw_active, want["efc_active"])
    got = {name: output[:data.nenv].reshape(want[name].shape).astype(want[name].dtype, copy=False)
           for name, output in zip(compiled.writes, outputs, strict=True)}
    _testing.assert_kernel_fields(SEGMENT, "constraints", got, want)


def _compare(mjm, sources, dtype, model_name="*"):
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype)
    reference = loader.put_data(mjm, testing.staged(mjm, sources, "mj_forward"), model, np.float64)
    data = data.replace(**{name: np.full_like(getattr(data, name), 7) for name in segment.BINDING.writes})
    result = segment.run(model, data)
    layout = make_constraint_layout(model)
    rows = next(f.rows for f in layout.families if f.name == "equality_joint")
    outside = np.ones(layout.nefc_max, dtype=bool)
    outside[rows] = False
    for name in segment.BINDING.writes:
        before, after = getattr(data, name), getattr(result, name)
        assert np.all(before == before.dtype.type(7))
        np.testing.assert_array_equal(after[:, outside], before[:, outside])
    fields = ("efc_J", "efc_pos", "efc_active", "efc_margin", "efc_frictionloss")
    testing.assert_fields({name: getattr(result, name)[:, rows] for name in fields},
                          {name: getattr(reference, name)[:, rows] for name in fields},
                          segment.BINDING.segment, model_name, dtype)
    np.testing.assert_array_equal(result.efc_pos_imp[:, rows], result.efc_pos[:, rows])
    for row in range(rows.start, rows.stop):
        eq_id = layout.efc_id[row]
        active = reference.efc_active[:, row]
        weight = dtype(mjm.dof_invweight0[mjm.jnt_dofadr[mjm.eq_obj1id[eq_id]]])
        if mjm.eq_obj2id[eq_id] >= 0:
            weight += dtype(mjm.dof_invweight0[mjm.jnt_dofadr[mjm.eq_obj2id[eq_id]]])
        np.testing.assert_array_equal(result.efc_invweight[:, row], weight * active)
        for name in ("solref", "solimp"):
            expected = getattr(mjm, "eq_" + name)[eq_id].astype(dtype) * active[:, None]
            np.testing.assert_array_equal(getattr(result, "efc_" + name)[:, row], expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cone", [mujoco.mjtCone.mjCONE_ELLIPTIC, mujoco.mjtCone.mjCONE_PYRAMIDAL])
def test_reference_constraints(dtype, cone):
    mjm = testing.model("constraints")
    mjm.opt.cone = cone
    sources = testing.states(mjm, mjm.nkey)
    for key, source in enumerate(sources):
        mujoco.mj_resetDataKeyframe(mjm, source, key)
    _compare(mjm, sources, dtype, "constraints")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 7])
def test_single_and_quartic(dtype, nenv):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><compiler angle="radian"/><worldbody>
      <body><joint name="a" ref="0.25"/><geom size=".1"/></body>
      <body><joint name="b" type="slide" ref="-0.5"/><geom size=".2"/></body></worldbody>
      <equality><joint joint1="a" polycoef=".75 8 7 6 5"/>
      <joint joint1="b" joint2="a" polycoef="-.5 .5 2 -3 4"/></equality></mujoco>''')
    sources = testing.states(mjm, nenv)
    for env, source in enumerate(sources):
        source.qpos[:] = mjm.qpos0 + np.array([.5 - env * .25, -.25])
        source.eq_active[:] = [env % 3 != 1, env % 3 != 2]
    _compare(mjm, sources, dtype)


@pytest.mark.parametrize("name,disabled", [("constraints", True), ("pendula", False)])
def test_disable_equality_or_absent(name, disabled):
    mjm = testing.model(name)
    if disabled:
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_EQUALITY
    model = loader.put_model(mjm)
    data = loader.make_data(model, 1)
    assert not any(f.name == "equality_joint" for f in make_constraint_layout(model).families)
    assert segment.run(model, data) is data
