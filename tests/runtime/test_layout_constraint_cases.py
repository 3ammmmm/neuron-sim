"""Whole CG exits, from scrubbed pre-solve data through the segment dispatcher."""

import copy
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout_constraint, loader
from tests.support.cases.cases import rebuild
from tests.solver.core.test_solver_common_behaviour import _cost
from tests.runtime.test_launcher_behaviour import CG, RECIPE, _before_constraint, metrics, mjref
from tests.constraint.core.test_efc_jac import compile_program
from tests.scenarios.test_cg_stop_fixture import build as mixed_batch

from tests.support.mujoco_reference import kernel_compare
from tests.support.mujoco_reference import runner


@pytest.fixture(scope='module')
def boxstack():
    return _before_constraint('training', 0.)


def problem(case, boxstack):
    if case in ('one', 'two'):
        mjm, source = boxstack
        return mjref.with_options(mjm, {'iterations': 1 if case == 'one' else 2}), [source], 'boxstack'
    if case in ('mixed', 'capped'):
        batch = mixed_batch()
        batch.model.opt.tolerance = 1200
        batch.model.opt.iterations = 2 if case == 'mixed' else 1
        batch.model.opt.ls_iterations = 1
        return batch.model, (batch.inputs * 4)[:7], 'constraints'
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option solver="CG" iterations="2" ls_iterations="1"/>
        <worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 1"><freejoint/>
        <geom size=".1"/></body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    assert source.nefc == 0
    return mjm, [source] * 129, '*'


def diagnostic_results(mjm, source, name, mode, result, numpy_ref, level, tols):
    reference_model = mjref.with_options(mjm, CG.ref_opt)
    own, reference = copy.copy(source), copy.copy(source)
    mujoco.mj_fwdConstraint(mjm, own)
    mujoco.mj_fwdConstraint(reference_model, reference)
    snap = runner.snapshot(CG, reference_model, reference, {})

    def diagnostics(qacc):
        return mjref.solver_diagnostics(reference_model, reference, qacc)

    base, best = diagnostics(own.qacc), diagnostics(reference.qacc)
    converged = mode == 'validation' and (not source.nefc or own.solver_niter[0] < mjm.opt.iterations)
    start = diagnostics(source.qacc_smooth)['cost']
    if not mjm.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_WARMSTART:
        start = min(start, diagnostics(source.qacc_warmstart)['cost'])
    snap.update(ref_cost=best['cost'], base_cost=max(base['cost'], best['cost']),
                base_grad=max(base['grad'], best['grad']), gap=max(0., start - best['cost']),
                converged=converged, budget=not converged, fixed=mode == 'training')
    comparison = runner.Case(CG, 'solve_cg@' + mode, name, '', mode, 1, 0, 0, 1, mjm, reference_model,
                             [source], [snap], {})
    costs = [row for row in runner.compare(comparison, result, tols, level, 'float32')
             if row.field in ('solver_cost', 'solver_grad')]
    assert [row.field for row in costs] == ['solver_cost']
    return costs + kernel_compare.kernel_vs_reference(comparison, result, numpy_ref, tols)


@pytest.mark.parametrize('level', [pytest.param('float32', marks=pytest.mark.simulator),
                                   pytest.param('kernel', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['one', 'two', 'mixed', 'empty', 'capped'])
def test_exit(case, level, boxstack, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    mjm, raw, name = problem(case, boxstack)
    mjm = mjref.round_model_f32(mjm)
    unique = {}
    for source in raw:
        if id(source) not in unique:
            item = unique[id(source)] = copy.copy(source)
            mjref.round_data_f32(item)
            mjref.scrub(item, CG.scrub)
    sources = [unique[id(source)] for source in raw]
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, sources, model, np.float32)
    mode = 'training' if mjm.opt.tolerance == 0 else 'validation'
    data = data.replace(flags=np.arange(data.nenv, dtype=np.int32) + 8,
                        overflow_count=np.full_like(data.overflow_count, 11))
    numpy_ref = launcher.run_segment(model, data, 'solve_cg', device='reference')
    rounds, launches = [], []
    simulate = _conv.Kernel.simulate_batch

    def launch(leaf, *args):
        if leaf.segment == 'cg_iteration' and launches[-1] == 'cg_iteration':
            previous = rounds[-1]
            for key, value in zip(leaf.input_names, args, strict=True):
                old_key = 'next_active' if key == 'entry_active' else key
                if old_key in previous:
                    np.testing.assert_array_equal(value, previous[old_key], err_msg=key)
        if level == 'kernel':
            folder = tmp_path / str(len(launches))
            folder.mkdir()
            values, _, counts = compile_program(leaf, args, folder)
        else:
            values = simulate(leaf, *args)
        launches.append(leaf.segment)
        if leaf.segment == 'cg_iteration':
            rounds.append(dict(zip(leaf.output_names, values, strict=True)))
        return values

    with patch.object(_conv.Kernel, 'simulate_batch', launch):
        if level == 'float32':
            with _testing.simulator_only():
                result = launcher.run_segment(model, data, 'solve_cg', device='sim')
        else:
            result = launcher.run_segment(model, data, 'solve_cg', device='sim')
    assert launches[0] == 'cg_start'
    np.testing.assert_array_equal(result.flags, numpy_ref.flags)
    np.testing.assert_array_equal(result.overflow_count, numpy_ref.overflow_count)
    exported = loader.get_data(model, result)
    reference = loader.get_data(model, numpy_ref)
    tols = metrics.Tolerances.load()
    for env, source in enumerate(sources):
        first = next(index for index, item in enumerate(sources) if item is source)
        if first != env:
            for key in (*CG.writes, 'efc_force'):
                np.testing.assert_array_equal(exported[key][first], exported[key][env])
        slots = layout_constraint._destinations(mjm, source, model, layout_constraint.make_constraint_layout(model))
        assert (slots >= 0).all()

        def check(acc, force, generalized, slots=slots, source=source):
            return metrics.check_solve(mjm, source, 'solve_cg@' + mode, tols, level, model=name,
                                       qacc=acc, efc_force=force[slots], rows=np.arange(source.nefc),
                                       qfrc_constraint=generalized)

        rows = check(result.qacc[env], result.efc_force[env], result.qfrc_constraint[env])
        assert len(rows) == 3 and all(row.ok for row in rows), [row.line() for row in rows if not row.ok]
        if first != env:
            continue
        diagnostics = diagnostic_results(mjm, source, name, mode,
                                         {key: value[env:env+1] for key, value in exported.items()},
                                         {key: value[env:env+1] for key, value in reference.items()}, level, tols)
        checks = rows + diagnostics
        assert all(row.ok for row in checks), [row.line() for row in checks if not row.ok]
        if case == 'two':
            stale = check(*(rounds[0][key][0].ravel() for key in ('qacc', 'efc_force', 'qfrc_constraint')))
            assert not all(row.ok for row in stale)
    if case != 'empty':
        assert len(rounds) == mjm.opt.iterations
    if case == 'capped':
        failed = np.any(result.overflow_count != data.overflow_count, axis=1)
        assert failed.any() and not failed.all()
    if case == 'mixed':
        active = rounds[0]['next_active'].ravel()[:data.nenv].astype(bool)
        assert active.any() and not active.all()
        for key in ('qacc', 'efc_force', 'qfrc_constraint'):
            before = rounds[0][key].reshape(128, -1)[:data.nenv]
            np.testing.assert_array_equal(getattr(result, key)[~active], before[~active])
            assert np.any(getattr(result, key)[active] != before[active])
    if case == 'empty':
        np.testing.assert_array_equal(result.qacc, data.qacc_smooth)
        np.testing.assert_array_equal(result.efc_force, 0.)
        np.testing.assert_array_equal(result.qfrc_constraint, 0.)


@pytest.mark.simulator
@pytest.mark.parametrize('enabled', [True, False], ids=['warm', 'disabled'])
def test_zero_budget_start(enabled):
    from tests.support import kernel_contract_checks as _testing

    mjm, source = rebuild(RECIPE)
    mujoco.mj_step(mjm, source)
    mujoco.mj_step1(mjm, source)
    mujoco.mj_fwdActuation(mjm, source)
    mujoco.mj_fwdAcceleration(mjm, source)
    mjm.opt.iterations = 0
    if not enabled:
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_WARMSTART
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [source, source], model, np.float32)
    smooth = data.qacc_smooth
    warm = data.qacc_warmstart.copy()
    warm[1] = smooth[1] - (warm[1] - smooth[1])
    costs = [_cost(mjm, source, candidate.astype(np.float64)) for candidate in warm]
    assert costs[0] < _cost(mjm, source, source.qacc_smooth) < costs[1]
    data = data.replace(qacc_warmstart=warm)
    with _testing.simulator_only():
        got = launcher.run_segment(model, data, 'solve_cg', device='sim')
    np.testing.assert_array_equal(got.qacc[0], warm[0] if enabled else smooth[0])
    np.testing.assert_array_equal(got.qacc[1], smooth[1])
    np.testing.assert_array_equal(got.solver_niter, 0)
    numpy_ref = launcher.run_segment(model, data, 'solve_cg', device='reference')
    for key in ('flags', 'overflow_count'):
        np.testing.assert_array_equal(getattr(got, key), getattr(numpy_ref, key))
