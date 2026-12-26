# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0).
# Changes: compare fixed tendon slots.
"""Tendon equality rows compared with MuJoCo and unchanged sibling rows."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.core.constraint_equality_tendon.static import BINDING, tables
from neuron_sim.constraint.core.constraint_equality_tendon.static import STAGES
from neuron_sim.constraint.core.constraint_equality_tendon import reference as numpy_ref
from neuron_sim.constraint.core.constraint_equality_tendon import reference as tendon
from neuron_sim.types import DisableBit

SEGMENT = BINDING.segment
MODEL = 'constraints'


def _fields(data):
    return {name: getattr(data, name) for name in BINDING.writes}


def _dirty(data):
    rng = np.random.default_rng(51)
    return data.replace(**{name: (rng.integers(2, size=field.shape).astype(bool) if field.dtype == bool
                                  else rng.standard_normal(field.shape, dtype=np.float32))
                           for name, field in _fields(data).items()})


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,group', [(128, 1), (256, 1), (7, 4)])
def test_against_reference(nenv, group):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_equality_tendon import kernel as tendon

    assert tendon.BINDING is BINDING is numpy_ref.BINDING
    _testing.check_against_reference(SEGMENT, MODEL, nenv, group, 37)


@pytest.mark.simulator
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, MODEL)


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['dense', 'sparse'])
def test_row_selection(mode):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_equality_tendon import kernel as tendon

    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option jacobian="{mode}"/>
      <worldbody><body><joint name="slide" type="slide"/><geom size=".1"/></body></worldbody>
      <tendon><fixed name="a"><joint joint="slide" coef="2"/></fixed>
      <fixed name="b"><joint joint="slide" coef="1"/></fixed></tendon>
      <equality><tendon tendon1="a" polycoef=".5 3 2 1 1"/><joint joint1="slide"/>
      <tendon tendon1="a" tendon2="b" polycoef="1 2 0 0 0"/></equality></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    data = _dirty(loader.make_data(model, 7, dtype=np.float32))
    data.ten_J[:] = [[[2.], [1.]]]
    data.ten_length[:] = [3., 1.]
    data.eq_active[:, 0] = np.arange(7) % 2 == 0
    data.eq_active[:, 2] = np.arange(7) % 3 != 0
    original = {name: value.copy() for name, value in _fields(data).items()}
    with _testing.simulator_only():
        actual = tendon.build(model).simulate(data)
    expected = numpy_ref.run(model, data)
    for name, field in _fields(actual).items():
        np.testing.assert_array_equal(field, getattr(expected, name), err_msg=name)
        np.testing.assert_array_equal(getattr(data, name), original[name])
    rows = tables(model)[0]
    np.testing.assert_array_equal(actual.efc_active[:, rows.start], data.eq_active[:, 0])
    np.testing.assert_array_equal(actual.efc_pos[:, rows.start], 2.5 * data.eq_active[:, 0])
    np.testing.assert_array_equal(actual.efc_J[:, rows.stop-1], 0.)
    np.testing.assert_array_equal(actual.efc_active[:, rows.stop-1], data.eq_active[:, 2] & (mode == 'sparse'))


@pytest.mark.simulator
@pytest.mark.parametrize('flag', [DisableBit.EQUALITY, DisableBit.CONSTRAINT, None])
def test_absent_family(flag):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_equality_tendon import kernel as tendon

    mjm = testing.model(MODEL) if flag is not None else mujoco.MjModel.from_xml_string('<mujoco/>')
    if flag is not None:
        mjm.opt.disableflags |= flag
    model = loader.put_model(mjm)
    data = _dirty(loader.make_data(model, 7, dtype=np.float32))
    assert tables(model) is None
    with _testing.simulator_only():
        actual = tendon.build(model).simulate(data)
    for name, field in _fields(data).items():
        np.testing.assert_array_equal(getattr(actual, name), field)


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_equality_tendon import kernel as tendon

    peak = _testing.check_capacity(SEGMENT, MODEL, 1)
    assert _testing.check_capacity(SEGMENT, MODEL, 4) == 4 * peak
    with pytest.raises(_conv.CapacityError, match='bytes/partition exceeds'):
        tendon.build(loader.put_model(testing.model(MODEL)), _conv.CAPACITY // peak + 1)


@pytest.mark.compiled
def test_compiles():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, MODEL) > 0


@pytest.mark.compiled
def test_compiled_fields(tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_equality_tendon import kernel as tendon
    from tests.support.compiled import fresh

    compiler = fresh()
    model, data = _testing.fixture(SEGMENT, MODEL, 7, 19)
    model = model.cast(np.float32)
    data = _dirty(data)
    data.eq_active[::2] = False
    kernel = tendon.build(model)
    neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert neff
    want = _fields(numpy_ref.run(model, data))
    got = {name: physical[:data.nenv].reshape(want[name].shape) for name, physical in
           zip(kernel.output_names, outputs, strict=True)}
    _testing.assert_kernel_fields(SEGMENT, MODEL, got, want)


def _check(mjm, sources, dtype):
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, testing.staged(mjm, sources, *STAGES), model, dtype=dtype)
    dirty = {name: np.full_like(getattr(data, name), 13) for name in tendon.BINDING.writes}
    data = data.replace(**dirty)
    output = launcher.run_segment(model, data, tendon.BINDING.segment, device='reference')
    layout = make_constraint_layout(model)
    rows = next((family.rows for family in layout.families if family.name == 'equality_tendon'), None)
    if rows is None:
        assert output is data
        return
    other = np.ones(layout.nefc_max, dtype=bool)
    other[rows] = False
    for name, original in dirty.items():
        np.testing.assert_array_equal(original, 13 if original.dtype != bool else True)
        np.testing.assert_array_equal(getattr(output, name)[:, other], original[:, other])
    fields = ('efc_J', 'efc_pos', 'efc_active', 'efc_margin', 'efc_frictionloss')
    ids = layout.efc_id[rows]
    expected = {name: np.zeros_like(getattr(output, name)[:, rows], dtype=bool if name == 'efc_active' else float)
                for name in fields}
    for env, source in enumerate(testing.staged(mjm, sources, 'mj_forward')):
        for column, eq in enumerate(ids):
            match = np.flatnonzero((source.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (source.efc_id == eq))
            if not match.size:
                continue
            row, = match
            expected['efc_active'][env, column] = True
            for name in ('efc_pos', 'efc_margin', 'efc_frictionloss'):
                expected[name][env, column] = getattr(source, name)[row]
            if mujoco.mj_isSparse(mjm):
                start = source.efc_J_rowadr[row]
                span = slice(start, start + source.efc_J_rownnz[row])
                expected['efc_J'][env, column, source.efc_J_colind[span]] = source.efc_J[span]
            else:
                expected['efc_J'][env, column] = source.efc_J[row * mjm.nv:(row + 1) * mjm.nv]
    testing.assert_fields({name: getattr(output, name)[:, rows] for name in fields}, expected,
                          tendon.BINDING.segment, dtype=dtype)
    active = expected['efc_active']
    np.testing.assert_array_equal(output.efc_pos_imp[:, rows], output.efc_pos[:, rows])
    for column, eq in enumerate(ids):
        objects = [obj for obj in (mjm.eq_obj1id[eq], mjm.eq_obj2id[eq]) if obj >= 0]
        weight = np.sum(mjm.tendon_invweight0[objects].astype(dtype))
        np.testing.assert_array_equal(output.efc_invweight[:, rows][:, column], weight * active[:, column])
        for name in ('solref', 'solimp'):
            expected = getattr(mjm, 'eq_' + name)[eq].astype(dtype) * active[:, column, None]
            np.testing.assert_array_equal(getattr(output, 'efc_' + name)[:, rows][:, column], expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_constraints(dtype):
    mjm = testing.model('constraints')
    sources = testing.states(mjm, mjm.nkey)
    for key, source in enumerate(sources):
        mujoco.mj_resetDataKeyframe(mjm, source, key)
    _check(mjm, sources, dtype)


def test_disable_equality():
    mjm = testing.model('constraints')
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_EQUALITY
    _check(mjm, testing.states(mjm, 1), np.float64)


def _model(equalities, jacobian='dense'):
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option jacobian="{jacobian}"/>
      <worldbody><body><joint name="j" type="slide" ref=".25"/><geom size=".1"/></body></worldbody>
      <tendon><fixed name="a"><joint joint="j" coef="2"/></fixed>
      <fixed name="b"><joint joint="j" coef="1"/></fixed></tendon>
      <equality>{equalities}</equality></mujoco>''')


def test_single_tendon():
    mjm = _model('<tendon tendon1="a" polycoef=".4 3 2 1 1"/>')
    _check(mjm, testing.states(mjm, 1), np.float64)


def test_environment_activation():
    mjm = _model('<tendon tendon1="b"/><joint joint1="j"/>'
                 '<tendon tendon1="a" tendon2="b" solref=".04 1.5" polycoef=".1 2 3 4 5"/>')
    sources = testing.states(mjm, 7)
    for index, source in enumerate(sources):
        source.qpos[:] = index / 4
        source.eq_active[:] = (index % 2, True, index % 3 != 0)
    _check(mjm, sources, np.float32)


@pytest.mark.parametrize('jacobian', ['dense', 'sparse'])
def test_cancelled_jacobian(jacobian):
    mjm = _model('<tendon tendon1="a" tendon2="b" polycoef="1 2 0 0 0"/>', jacobian)
    _check(mjm, testing.states(mjm, 1), np.float64)


def test_no_tendon_equality():
    mjm = _model('<joint joint1="j"/>')
    _check(mjm, testing.states(mjm, 1), np.float64)
