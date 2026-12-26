# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0).
# Changes: compare fixed joint-limit slots.
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.core.constraint_limit_joint import reference as limit
from neuron_sim.constraint.core.constraint_limit_joint import reference as numpy_ref
from neuron_sim.constraint.core.constraint_limit_joint.static import BINDING, slots
from neuron_sim.runtime import loader
from neuron_sim.types import ConstraintType
from tests.support import compiled
from tests.support import fixtures as testing

SEGMENT = BINDING.segment
MODELS = ('humanoid', 'constraints', 'pendula')


@pytest.mark.simulator
@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize(('nenv', 'group'), [(128, 1), (256, 2)])
def test_against_reference(model, nenv, group):
    from neuron_sim.constraint.core.constraint_limit_joint import kernel
    from tests.support import kernel_contract_checks as _testing

    assert kernel.BINDING is BINDING is numpy_ref.BINDING
    _testing.check_against_reference(SEGMENT, model, nenv, group, 19)


@pytest.mark.simulator
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, 'constraints')


@pytest.mark.simulator
def test_edges_and_writeback():
    from neuron_sim.constraint.core.constraint_limit_joint import kernel
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><compiler angle="radian"/><worldbody>
        <body><joint type="ball" range="0 .5" frictionloss="1"/><geom size=".1"/>
        <body pos="0 0 1"><joint type="hinge" range="-.5 .5" margin=".75"/><geom size=".1"/></body>
        </body></worldbody></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.make_data(model, 6, np.float32)
    for field in BINDING.writes:
        getattr(data, field)[:] = 37
    angles = np.array([0., 1.e-8, .4999, .5001, np.pi, 4.])
    data.qpos[:, 0] = np.cos(angles / 2)
    data.qpos[:, 1:4] = np.sin(angles[:, None] / 2) * np.array([2., -3., 6.]) / 7.
    data.qpos[:, 4] = [-1., 1., 0., -.25, .25, 0.]
    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        actual = kernel.build(model).simulate(data)
    family = slots(model)
    active = actual.efc_active[:, family.rows]
    np.testing.assert_array_equal(active[:, family.ball[0]], angles > .5)
    np.testing.assert_array_equal(active[:3, family.scalar], [[1, 0], [0, 1], [1, 1]])
    _testing.assert_kernel_fields(SEGMENT, '*', {name: getattr(actual, name) for name in BINDING.writes},
                                 {name: getattr(expected, name) for name in BINDING.writes})
    for field in BINDING.writes:
        np.testing.assert_array_equal(getattr(data, field), True if field == 'efc_active' else 37)


@pytest.mark.simulator
def test_slide_margin_boundary():
    from neuron_sim.constraint.core.constraint_limit_joint import kernel
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
        <joint type="slide" range="-1 1" margin=".25"/><geom size=".1"/>
        </body></worldbody></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.make_data(model, 6, np.float32)
    boundary = np.float32(.75)
    magnitudes = np.array([np.nextafter(boundary, np.float32(0)), boundary,
                           np.nextafter(boundary, np.float32(1))])
    data.qpos[:, 0] = np.concatenate((-magnitudes, magnitudes))
    with _testing.simulator_only():
        result = kernel.build(model).simulate(data)
    rows = slots(model).rows
    expected = [[0, 0], [0, 0], [1, 0], [0, 0], [0, 0], [0, 1]]
    np.testing.assert_array_equal(result.efc_active[:, rows], expected)
    np.testing.assert_array_equal(result.efc_J[:, rows, 0], np.array(expected) * [1, -1])


@pytest.mark.simulator
@pytest.mark.compiled
def test_without_limits():
    from neuron_sim.constraint.core.constraint_limit_joint import kernel
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size="1"/></worldbody></mujoco>')
    model = loader.put_model(mjm)
    data = loader.make_data(model, 7, np.float32)
    built = kernel.build(model)
    with _testing.simulator_only():
        assert built.simulate(data) is data
    assert built.compile()['seconds'] > 0


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('model', MODELS)
def test_build(model):
    from tests.support import kernel_contract_checks as _testing

    assert 0 < _testing.check_capacity(SEGMENT, model, 1) < _testing.check_capacity(SEGMENT, model, 4)
    assert _testing.check_compiles(SEGMENT, model) > 0


@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
def test_compiled(name, tmp_path):
    from neuron_sim.constraint.core.constraint_limit_joint import kernel
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled.fresh()
    model, data = _testing.fixture(SEGMENT, name, 7, 42)
    model = model.cast(np.float32)
    group = slots(model)
    for row, address, side in zip(group.scalar, group.scalar_qpos, group.side, strict=True):
        sign = 1 if side else -1
        data.qpos[side::2, address] = model.jnt_range[group.joint[row], side] + sign * .125
    for addresses in group.ball_qpos:
        data.qpos[:3, addresses] = [[1, 0, 0, 0], [.25, .5, -.75, 1], [-.25, .5, -.75, 1]]
    built = kernel.build(model)
    expected = numpy_ref.run(model, data)
    neff, outputs = compiler.compile_trn2(built.function, *next(built.batches(data)), artifacts_dir=str(tmp_path),
                                          simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    want = {field: getattr(expected, field)[:, group.rows] for field in BINDING.writes}
    got = {field: array[:data.nenv].reshape(want[field].shape).astype(want[field].dtype)
           for field, array in zip(BINDING.writes, outputs, strict=True)}
    _testing.assert_kernel_fields(SEGMENT, name, got, want)


def compare(mjm, sources, dtype, name='*'):
    model = loader.put_model(mjm).cast(dtype)
    expected = loader.put_data(mjm, testing.staged(mjm, sources, 'mj_forward'), model, dtype)
    fields = limit.BINDING.writes
    data = expected.replace(**{field: np.full_like(getattr(expected, field), 37) for field in fields})
    result = limit.run(model, data)
    family = expected.efc_type[0] == ConstraintType.LIMIT_JOINT
    compared = ('efc_active', 'efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss')
    testing.assert_fields({key: getattr(result, key)[:, family] for key in compared},
                          {key: getattr(expected, key)[:, family] for key in compared},
                          limit.BINDING.segment, name, dtype)
    active = expected.efc_active[:, family]
    for key in fields:
        sentinel = True if key == 'efc_active' else 37
        np.testing.assert_array_equal(getattr(data, key), sentinel)
        np.testing.assert_array_equal(getattr(result, key)[:, ~family], sentinel)
        np.testing.assert_array_equal(getattr(result, key)[:, family][~active], 0)
    joint = expected.efc_id[0, family]
    for key, constants in [('efc_solref', model.jnt_solref), ('efc_solimp', model.jnt_solimp),
                           ('efc_invweight', model.dof_invweight0[model.jnt_dofadr])]:
        got = getattr(result, key)[:, family]
        np.testing.assert_array_equal(got[active], np.broadcast_to(constants[joint], got.shape)[active])
    pos_imp = result.efc_pos[:, family] - result.efc_margin[:, family]
    np.testing.assert_array_equal(result.efc_pos_imp[:, family], pos_imp)
    return result.efc_active[:, family]


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_constraints(dtype):
    mjm = testing.model('constraints')
    sources = testing.states(mjm, mjm.nkey)
    for key, source in enumerate(sources):
        mujoco.mj_resetDataKeyframe(mjm, source, key)
    assert compare(mjm, sources, dtype, 'constraints').any()


def single_joint(kind, bounds, margin):
    return mujoco.MjModel.from_xml_string(f'''<mujoco><compiler angle="radian"/><worldbody>
      <body><joint type="{kind}" range="{bounds}" margin="{margin}" frictionloss=".1"/>
      <geom size=".1"/></body></worldbody></mujoco>''')


@pytest.mark.parametrize('kind', ['slide', 'hinge'])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_margin(kind, dtype):
    mjm = single_joint(kind, '-0.5 0.5', 0.125)
    sources = testing.states(mjm, 4)
    for source, position in zip(sources, [-0.625, 0.4375, -0.375, 0], strict=True):
        source.qpos[0] = position
    active = compare(mjm, sources, dtype)
    np.testing.assert_array_equal(active, [[1, 0], [0, 1], [0, 0], [0, 0]])


def test_overlapping_margins():
    mjm = single_joint('hinge', '-0.5 0.5', 0.75)
    source, = testing.states(mjm, 1)
    source.qpos[0] = 0
    np.testing.assert_array_equal(compare(mjm, [source], np.float64), [[True, True]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_ball_threshold(dtype):
    mjm = single_joint('ball', '0 0.5', 0)
    sources = testing.states(mjm, 4)
    axis = np.array([2, -3, 6]) / 7
    for source, angle in zip(sources, [0, .4999, .5001, 4], strict=True):
        source.qpos[:] = np.r_[np.cos(angle / 2), axis * np.sin(angle / 2)]
    np.testing.assert_array_equal(compare(mjm, sources, dtype), [[0], [0], [1], [1]])


def test_no_limit_rows():
    mjm = single_joint('hinge', '-1 1', .1)
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_LIMIT
    model = loader.put_model(mjm)
    data = loader.make_data(model, 4)
    assert limit.run(model, data) is data
