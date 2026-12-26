"""Monolithic CG operating points and the accepted-step stopping contract.
"""

from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.cg.solve_cg import static as tables
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from tests.runtime.test_cg_exit_flags_fixture import assert_cg_exit_diagnostics, build_cg_exit_case
from tests.scenarios.test_cg_stop_fixture import build
from tests.solver.core.test_cg_warmstart_inputs import cg_warmstart_inputs
from tests.solver.core.test_cg_zero_step_row_force import c_point
from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import mjref
from tests.support.mujoco_reference import runner
from tests.support.mujoco_reference import segments


def _case(name, index, mode, group):
    case = runner.build_case(segments.get('solve_cg'), name, mjref.model_files(name)[index],
                             variant=mode, seed=0, group=group, nenv=4)
    assert case.mjm_e.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_ISLAND
    return case


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['training', 'validation'])
@pytest.mark.parametrize('name,index', [('constraints', 0), ('boxstack', 1)])
def test_operating_points(name, index, mode, dtype):
    case = _case(name, index, mode, 0)
    model = loader.put_model(case.mjm_e).cast(dtype)
    assert model.opt.iterations == (8 if mode == 'training' else 100)
    assert (model.opt.tolerance == 0) == (mode == 'training')
    data = loader.put_data(case.mjm_e, case.inputs, model, dtype)
    result = solve_cg.run(model, data)
    for field in ('qacc', 'qfrc_constraint', 'efc_force', 'solver_niter'):
        actual, source = getattr(result, field), getattr(data, field)
        assert actual.shape == source.shape
        assert actual.dtype == source.dtype == (np.int32 if field == 'solver_niter' else dtype)
    assert solve_cg.BINDING is tables.BINDING
    results = runner.compare(case, loader.get_data(model, result), metrics.Tolerances.load(), dtype.__name__,
                             dtype.__name__)
    assert results and all(row.ok for row in results), [row.line() for row in results if not row.ok]


def test_round_29_uses_selected_descent():
    case = _case('quadratic_frictionloss', 0, 'validation', 1)
    model = loader.put_model(case.mjm_e).cast(np.float32)
    data = loader.put_data(case.mjm_e, case.inputs, model, np.float32)
    ctx = solve_cg.init(model, data)
    for _ in range(28):
        ctx = solve_cg.iteration(model, data, ctx)
        assert not solve_cg._converged(model, ctx)[0]
    selected = solve_cg.linesearch_result(model, data, ctx)
    with patch.object(solve_cg, 'linesearch_result', return_value=selected) as search:
        end = solve_cg.iteration(model, data, ctx)
    search.assert_called_once_with(model, data, ctx)
    endpoint, alpha, delta_cost = selected
    for field in ('qacc', 'Ma', 'cost', 'qfrc_constraint', 'efc_force'):
        np.testing.assert_array_equal(getattr(end, field), getattr(endpoint, field), strict=True, err_msg=field)
    np.testing.assert_array_equal(end.alpha, alpha, strict=True)
    np.testing.assert_array_equal(end.improvement, -delta_cost, strict=True)
    assert end.alpha[0] > 0 and end.cost[0] == ctx.cost[0]
    checks = metrics.check_line_search(case.mjm_e, case.inputs[0], ctx.qacc[0], ctx.search[0], end.alpha[0],
                                       end.improvement[0], case.key, metrics.Tolerances.load(), 'float32', case.model)
    assert checks and all(row.ok for row in checks), [row.line() for row in checks]
    assert end.improvement[0] * end.scale[0] >= model.opt.tolerance
    assert not solve_cg._converged(model, end)[0]
    assert solve_cg.run(model, data).solver_niter[0] > 30


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['training', 'validation'])
def test_exit_diagnostics(mode, dtype):
    case = build_cg_exit_case(mode, dtype)
    with patch.object(solve_cg._chol, 'factor', wraps=solve_cg._chol.factor) as factor:
        result = solve_cg.run(case.model, case.data)
    factor.assert_called_once()
    assert_cg_exit_diagnostics(case, result)
    np.testing.assert_array_equal(case.data.flags, case.old_flags)
    np.testing.assert_array_equal(case.data.overflow_count, case.old_counts)
    np.testing.assert_array_equal(result.solver_niter, [row.niter for row in case.witnesses])


@pytest.mark.parametrize('cap', [1, 14])
def test_freeze_against_c(cap):
    batch = build()
    batch.model.opt.iterations = cap
    references = testing.staged(batch.model, batch.inputs, 'mj_fwdConstraint')
    model = loader.put_model(batch.model)
    data = loader.put_data(batch.model, batch.inputs, model)
    expected = loader.put_data(batch.model, references, model)
    got = solve_cg.run(model, data)
    names = ('qacc', 'solver_niter')
    forces = ('qfrc_constraint', 'efc_force')
    testing.assert_fields({name: getattr(got, name) for name in names},
                          {name: getattr(expected, name) for name in names}, 'solve_cg@validation', 'constraints')
    for env, source in enumerate(batch.inputs):
        force_at_end = c_point(batch.model, source, model, got.qacc[env])
        testing.assert_fields({name: getattr(got, name)[env] for name in forces},
                              {name: getattr(force_at_end, name)[0] for name in forces},
                              'solve_cg@validation', 'constraints')
    if cap > 1:
        assert 0 < expected.solver_niter[0] < expected.solver_niter[1] == cap
        batch.model.opt.iterations = int(expected.solver_niter[0])
        at_stop = solve_cg.run(loader.put_model(batch.model), data)
        for name in (*names, *forces):
            np.testing.assert_array_equal(getattr(got, name)[0], getattr(at_stop, name)[0])


@pytest.mark.parametrize('disabled', [False, True])
def test_warmstart(disabled):
    model, data, expected = cg_warmstart_inputs(np.float32, disable_warmstart=disabled)
    np.testing.assert_array_equal(solve_cg.init(model, data).qacc, expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_training_tie_empty_and_stationary(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option solver="CG" iterations="8" tolerance="0"><flag island="disable"/></option>
      <worldbody><body><joint name="slide" type="slide" axis="1 0 0"/><geom size=".1" mass="1"/></body></worldbody>
      <equality><joint joint1="slide" solimp=".5 .5 .001"/></equality></mujoco>''')
    sources = [mujoco.MjData(mjm) for _ in range(3)]
    for source in sources:
        source.qfrc_applied[:] = 2
    sources[1].eq_active[0] = 0
    sources[2].qacc_warmstart[:] = 1
    inputs = testing.staged(mjm, sources, 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, inputs, model, dtype)
    reference = loader.put_data(mjm, testing.staged(mjm, inputs, 'mj_fwdConstraint'), model, dtype)
    mjm.opt.iterations = 0
    starts = testing.staged(mjm, inputs, 'mj_fwdConstraint')
    np.testing.assert_array_equal(solve_cg.init(model, data).qacc, [source.qacc for source in starts])
    with patch.object(solve_cg, 'linesearch_result', wraps=solve_cg.linesearch_result) as search:
        result = solve_cg.run(model, data)
    assert search.call_count == 8
    np.testing.assert_array_equal(reference.solver_niter, [1, 0, 0])
    for name in ('qacc', 'qfrc_constraint', 'efc_force', 'solver_niter', 'flags', 'overflow_count'):
        np.testing.assert_array_equal(getattr(result, name), getattr(reference, name), strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_single_round_certificate(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option solver="CG" iterations="1" tolerance="1e-8"><flag island="disable" warmstart="disable"/></option>
      <worldbody><body><joint name="slide" type="slide" axis="1 0 0"/><geom size=".1" mass="1"/></body></worldbody>
      <equality><joint joint1="slide" solimp=".5 .5 .001" solref="-1 -1"/></equality></mujoco>''')
    sources = [mujoco.MjData(mjm), mujoco.MjData(mjm)]
    sources[0].qpos[0], sources[1].qpos[0] = 2**-16, 0.125
    inputs = testing.staged(mjm, sources, 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    model = loader.put_model(mjm).cast(dtype)
    ref = loader.put_data(mjm, testing.staged(mjm, inputs, 'mj_fwdConstraint'), model, dtype)
    data = loader.put_data(mjm, inputs, model, dtype)
    result = solve_cg.run(model, data)
    np.testing.assert_array_equal(ref.solver_niter, [0, 1])
    for name in ('qacc', 'qfrc_constraint', 'efc_force', 'solver_niter'):
        np.testing.assert_array_equal(getattr(result, name), getattr(ref, name), strict=True)
    np.testing.assert_array_equal(result.overflow_count, data.overflow_count)
    np.testing.assert_array_equal(result.flags, data.flags)
