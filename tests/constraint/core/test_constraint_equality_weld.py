# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0).
# Changes: batched weld rows.
import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.core.constraint_equality_weld import reference as numpy_ref
from neuron_sim.constraint.core.constraint_equality_weld import reference as weld
from neuron_sim.constraint.core.constraint_equality_weld.static import BINDING, STAGES, groups
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.types import ConstraintType, DisableBit, EqType, ObjType
from tests.support import compiled
from tests.support import fixtures as testing

SEGMENT = BINDING.segment
MODEL = 'constraints'


@pytest.mark.simulator
def test_binding():
    from neuron_sim.constraint.core.constraint_equality_weld import kernel as weld

    assert weld.BINDING is numpy_ref.BINDING is BINDING


@pytest.mark.simulator
@pytest.mark.parametrize(('nenv', 'group'), [(1, 1), (7, 1), (128, 1), (129, 1), (256, 4)])
def test_reference(nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, MODEL, nenv, group, 103)


@pytest.mark.simulator
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, MODEL)


def mixed_fixture():
    mjm = testing.model(MODEL)
    mjm.site_quat[1] = (.5, .5, -.5, .5)
    mjm.site_quat[3] = (.5, -.5, .5, .5)
    model = loader.put_model(mjm)
    sources = testing.states(mjm, 7, 103)
    for env, state in enumerate(sources):
        state.eq_active[:] = (np.arange(model.neq) + env) % 3 != 0
    data = loader.put_data(mjm, testing.staged(mjm, sources, *STAGES), model, np.float32)
    return model, data.replace(**{name: np.full_like(getattr(data, name), 37) for name in BINDING.writes})


@pytest.mark.simulator
def test_mask_and_other_rows():
    from neuron_sim.constraint.core.constraint_equality_weld import kernel as weld
    from tests.support import kernel_contract_checks as _testing

    model, data = mixed_fixture()
    expected = numpy_ref.run(model.cast(np.float32), data)
    with _testing.simulator_only():
        actual = weld.build(model).simulate(data)
    _testing.assert_kernel_fields(SEGMENT, MODEL, {name: getattr(actual, name) for name in BINDING.writes},
                                 {name: getattr(expected, name) for name in BINDING.writes})
    rows = np.concatenate([block.flatten() for _, block, *_ in groups(model)])
    others = np.setdiff1d(np.arange(data.efc_pos.shape[1]), rows)
    for name in BINDING.writes:
        np.testing.assert_array_equal(getattr(actual, name)[:, others], getattr(data, name)[:, others])
        np.testing.assert_array_equal(getattr(data, name), True if name == 'efc_active' else 37)


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.constraint.core.constraint_equality_weld import kernel as weld
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    for group in (1, 4):
        assert _testing.check_capacity(SEGMENT, MODEL, group) > 0
    with pytest.raises(_conv.CapacityError, match='nv=.*212984'):
        weld.build(loader.put_model(testing.model(MODEL)), 65536)


@pytest.mark.simulator
def test_disabled_equality_preserves_other_rows():
    from neuron_sim.constraint.core.constraint_equality_weld import kernel as weld
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model(MODEL)
    mjm.opt.disableflags |= DisableBit.EQUALITY
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, testing.states(mjm, 1), model, np.float32)
    data = data.replace(**{name: np.full_like(getattr(data, name), 37) for name in BINDING.writes})
    with _testing.simulator_only():
        actual = weld.build(model).simulate(data)
    for name in BINDING.writes:
        np.testing.assert_array_equal(getattr(actual, name), getattr(data, name))


@pytest.mark.simulator
def test_aligned_body_to_world():
    from neuron_sim.constraint.core.constraint_equality_weld import kernel as weld
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body name="moving"><freejoint/>
        <geom size=".1"/></body></worldbody><equality><weld body1="moving"/></equality></mujoco>''')
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, testing.staged(mjm, [mujoco.MjData(mjm)], *STAGES), model, np.float32)
    with _testing.simulator_only():
        actual = weld.build(model).simulate(data)
    np.testing.assert_array_equal(actual.efc_active, True)
    np.testing.assert_array_equal(actual.efc_pos_imp, 0.)
    np.testing.assert_array_equal(actual.efc_pos, 0.)
    np.testing.assert_array_equal(actual.efc_J[0], np.diag([1., 1., 1., .5, .5, .5]))


@pytest.mark.compiled
def test_compile():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, MODEL) > 0


@pytest.mark.compiled
def test_compiled_values(tmp_path):
    from neuron_sim.constraint.core.constraint_equality_weld import kernel as weld
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled.fresh()
    model, data = mixed_fixture()
    expected = numpy_ref.run(model.cast(np.float32), data)
    kernel = weld.build(model)
    neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert neff
    want = {name: getattr(expected, name)[:, kernel.start:kernel.start + kernel.count] for name in kernel.writes}
    got = {name: output[:data.nenv, 0].reshape(ref.shape) for (name, ref), output in
           zip(want.items(), outputs, strict=True)}
    _testing.assert_kernel_fields(SEGMENT, MODEL, got, want)


def check_rows(mjm, sources, dtype):
    model = put_model(mjm).cast(dtype)
    before = testing.staged(mjm, sources, *STAGES)
    data = put_data(mjm, before, model, dtype)
    reference = put_data(mjm, testing.staged(mjm, sources, "mj_fwdPosition"), model, dtype)
    fields = weld.BINDING.writes
    initial = data.replace(**{name: np.full_like(getattr(data, name), 37) for name in fields})
    result = weld.run(model, initial)
    layout = make_constraint_layout(model)
    ids = np.flatnonzero(mjm.eq_type == EqType.WELD)
    rows = np.array([layout.starts[ConstraintType.EQUALITY, idx] + np.arange(6) for idx in ids])
    others = np.setdiff1d(np.arange(layout.nefc_max), rows)
    for name in fields:
        np.testing.assert_array_equal(getattr(initial, name), True if name == "efc_active" else 37)
        np.testing.assert_array_equal(getattr(result, name)[:, others], getattr(initial, name)[:, others])
    compared = ("efc_J", "efc_pos", "efc_margin", "efc_frictionloss", "efc_active")
    testing.assert_fields({name: getattr(result, name)[:, rows] for name in compared},
                          {name: getattr(reference, name)[:, rows] for name in compared}, weld.BINDING.segment,
                          dtype=dtype)
    for idx, block in zip(ids, rows, strict=True):
        active = reference.eq_active[:, idx, None]
        bodies = mjm.eq_obj1id[idx], mjm.eq_obj2id[idx]
        if mjm.eq_objtype[idx] == ObjType.SITE:
            bodies = mjm.site_bodyid[list(bodies)]
        weight = np.repeat(model.body_invweight0[bodies[0]] + model.body_invweight0[bodies[1]], 3)
        np.testing.assert_array_equal(result.efc_invweight[:, block], active * weight)
        for name in ("solref", "solimp"):
            expected = active[..., None] * getattr(model, "eq_" + name)[idx]
            actual = getattr(result, "efc_" + name)[:, block]
            np.testing.assert_array_equal(actual, np.broadcast_to(expected, actual.shape))
        expected = np.linalg.norm(reference.efc_pos[:, block], axis=-1, keepdims=True)
        testing.assert_fields({"efc_pos": result.efc_pos_imp[:, block]},
                              {"efc_pos": np.broadcast_to(expected, (len(before), 6))},
                              weld.BINDING.segment, dtype=dtype)


@pytest.mark.parametrize("cone", [0, 1])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_constraints(cone, dtype):
    mjm = testing.model("constraints")
    mjm.opt.cone = cone
    sources = testing.states(mjm, 7, seed=41)
    ids = np.flatnonzero(mjm.eq_type == EqType.WELD)
    for env, source in enumerate(sources):
        mujoco.mj_resetDataKeyframe(mjm, source, env % mjm.nkey)
        source.eq_active[ids] = (env + np.arange(len(ids))) % 3 != 0
    check_rows(mjm, sources, dtype)


def test_oriented_sites_and_body_to_world():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <site name="world" euler="45 -20 80"/><body name="box"><freejoint/><geom size=".1"/>
      <site name="offset" pos="-.3 .2 .1" euler="-35 40 60"/></body></worldbody><equality>
      <weld site1="world" site2="offset" torquescale="2.5"/><weld body1="box" anchor="2 .1 .2"
       relpose=".3 -.2 .1 .5 .5 .5 -.5" torquescale=".3"/><weld site1="offset" site2="world"
       torquescale="0"/></equality></mujoco>''')
    check_rows(mjm, testing.states(mjm, 3), np.float64)


@pytest.mark.parametrize("flag", [DisableBit.EQUALITY, DisableBit.CONSTRAINT])
def test_disable_equality(flag):
    mjm = testing.model("constraints")
    mjm.opt.disableflags |= flag
    model = put_model(mjm)
    data = put_data(mjm, testing.states(mjm, 1), model)
    assert not make_constraint_layout(model).ne
    assert weld.run(model, data) is data


def test_no_weld():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><joint name="a"/>
      <geom size=".2"/></body></worldbody><equality><joint joint1="a"/></equality></mujoco>''')
    model = put_model(mjm)
    data = put_data(mjm, testing.states(mjm, 1), model)
    assert make_constraint_layout(model).ne == 1
    assert weld.run(model, data) is data
