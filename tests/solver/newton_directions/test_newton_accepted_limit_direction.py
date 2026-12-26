# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
"""Replay the accepted-direction coupled slide fixture through a single resident kernel."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.newton.newton_commit_point.reference import newton_commit_point
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.constraint.core.test_efc_jac import compile_program
from tests.primitives.test_chol import _assert_close, check_residual
from tests.constraint.core.test_newton_limit_curvature_reference import _curvature


@pytest.fixture
def problem():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option solver="Newton" jacobian="dense" gravity="0 0 0"/>
      <worldbody><body><joint type="slide"/><geom size=".1" mass="2" contype="0" conaffinity="0"/>
      <body><joint type="slide" range="-1 1" solimplimit=".5 .5 .001" solreflimit="-8 -1"/>
      <geom size=".1" mass="3"/></body></body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[1] = 1.125
    source.qfrc_applied[:] = [1, 4]
    mujoco.mj_forward(mjm, source)
    assert source.nefc == 1 and source.efc_type.item() == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source], model, np.float32)
    row, = np.flatnonzero(data.efc_active[0])
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    jac = source.efc_J.reshape(mjm.nv)
    boundary = source.efc_aref.item() / jac[1]
    search = np.array([[0, 8]], np.float32)
    cases = []
    for offset, steps, index, states in [(-2, (0, .5, 1), 0, (False, True)),
                                         (-6, (0, 1, .5), 1, (True, False)),
                                         (-6, (0, .5, 1), 2, (True, True))]:
        start = np.array([[1, boundary + offset]], np.float32)
        refs = []
        for alpha in steps:
            acc = start[0].astype(np.float64) + alpha * search[0]
            jar = jac @ acc - source.efc_aref
            mujoco.mj_constraintUpdate(mjm, source, jar, None)
            active = source.efc_state.item() == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
            force = source.efc_force.item()
            grad = mass @ acc - source.qfrc_smooth - jac * force
            hessian = mass + active * source.efc_D.item() * np.outer(jac, jac)
            refs.append((acc, force, jar.item(), active, grad, hessian, np.linalg.solve(hessian, -grad)))
        assert (refs[index][3], refs[-1][3]) == states
        fields = (index, [ref[0] for ref in refs], [ref[1] for ref in refs], [ref[2] for ref in refs],
                  data.M[0], data.qfrc_smooth[0], data.efc_active[0, row], data.efc_D[0, row], data.efc_J[0, row])
        stale = np.zeros_like(data.efc_force)
        stale[0, row] = refs[-1][1]
        replay = data.replace(efc_force=stale)
        point = newton_commit_point(model, replay, start, search, np.array([steps[index]], np.float32))
        ctx = init_context(model, replay, point.qacc)
        grad = newton_generalized_gradient(model, replay, *point).grad
        hessian = _curvature(model, replay, ctx)
        numpy_ref = (point.qacc[0], point.efc_force[0, row], ctx.Jaref[0, row], ctx.active[0, row],
                grad[0], hessian[0], newton_direction(hessian, grad)[0])
        cases.append((fields, refs[index], numpy_ref))
    return model, cases


def run(problem, count, level, tmp_path):
    from neuron_sim.solver.newton_directions import newton_accepted_limit_direction as chain
    from tests.support import kernel_contract_checks as _testing

    model, cases = problem
    group = (count + 127) // 128
    kernel = chain.build(model, group, record_count=3)
    lanes = np.pad(np.arange(count) % len(cases), (0, 128 * group - count))
    args = tuple(np.ascontiguousarray(np.asarray(values)[lanes], dtype).reshape(shape)
                 for values, dtype, shape in zip(zip(*(case[0] for case in cases), strict=True),
                                                 kernel.dtypes, kernel.shapes, strict=True))
    if level == 'nki':
        with _testing.simulator_only():
            result = kernel.simulate_batch(*args)
    else:
        result, _, counts = compile_program(kernel, args, tmp_path)
    refs = [tuple(np.asarray(values)[lanes[:count]] for values in zip(*(case[col] for case in cases), strict=True))
            for col in (1, 2)]
    actual = [field.reshape((len(lanes), *ref.shape[1:]))[:count] for field, ref in zip(result, refs[0], strict=True)]
    return actual, refs


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_accepted_direction(problem, count, level, tmp_path):
    actual, references = run(problem, count, level, tmp_path)
    assert actual[-1].dtype == np.float32
    for reference in references:
        _assert_close(actual[-1], reference[-1])
    mujoco_reference, numpy_ref = references
    for field, expected in zip(actual[:-1], numpy_ref[:-1], strict=True):
        np.testing.assert_array_equal(field, expected)
    for index in (0, 1, 2, 3, 5):
        np.testing.assert_array_equal(actual[index], mujoco_reference[index].astype(actual[index].dtype))
    _assert_close(actual[4], mujoco_reference[4])
    direction = actual[-1]
    _, _, _, _, grad_ref, h_ref, dir_ref = references[0]
    check_residual(h_ref, direction[..., None], -grad_ref[..., None], 'float32')


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize('wrong', ['gradient', 'curvature'])
def test_last_trial_miswire(problem, wrong, level, monkeypatch, tmp_path):
    from neuron_sim.solver.newton_directions import newton_accepted_limit_direction as chain

    if wrong == 'gradient':
        commit = chain._newton_commit_point.emit
        monkeypatch.setattr(chain._newton_commit_point, 'emit', lambda cx, idx, records: commit(cx, idx, records[-1:]))
    else:
        refresh = chain._newton_accepted_limit.emit_indexed
        monkeypatch.setattr(chain._newton_accepted_limit, 'emit_indexed', lambda cx, idx, bank, *row:
                            refresh(cx, idx, bank.rows(bank.shape[0] - 1, 1), *row))
    actual, (reference, numpy_ref) = run(problem, 7, level, tmp_path)
    unchanged = 5 if wrong == 'gradient' else 4
    np.testing.assert_array_equal(actual[unchanged], numpy_ref[unchanged])
    for lane in (0, 1):
        with pytest.raises(AssertionError, match='solve_m_residual: .* > '):
            _assert_close(actual[-1][lane], reference[-1][lane])
    _assert_close(actual[-1][2], reference[-1][2])
