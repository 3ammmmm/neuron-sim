"""Distinguish the history read by four solves from the one physical commit."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.rigid.integrators.integrate_rk4 import reference as integrate_rk4
from tests.solver.newton import test_rk4_stage_warmstart_lineage as lineage

pytestmark = pytest.mark.parametrize('solver', ['solve_cg', 'solve_newton'])


def _batch(solver, enabled, dtype, count=7):
    mjm, sources, _, _ = lineage._scene(solver, 'training', enabled, count, dtype)
    mjm.opt.iterations = 1
    sources[4].qacc_warmstart[:] = 0
    sources[5].qacc_warmstart[:] = -256
    sources[6].qpos[:] = 0
    model = loader.put_model(mjm).cast(dtype)
    return mjm, sources, model, loader.put_data(mjm, sources, model, dtype)


def _commit(final, solutions):
    assert len(solutions) == 4
    last = solutions[-1]
    for other in (*solutions[:-1], final.qacc):
        assert np.any(last != other)
    np.testing.assert_array_equal(final.qacc_warmstart, last, strict=True, err_msg='physical commit')


def _cold_start(frame):
    assert len(frame.candidates) == 1, 'disabled warm candidate'
    np.testing.assert_array_equal(frame.start, frame.entry.qacc_smooth)


def _sim_trace(monkeypatch):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg

    frames, commits = [], []
    build, bind, segment = solve_cg.build, _rk4_plan._bind, launcher.run_segment

    def cg_plan(model, G=1):
        plan = build(model, G)

        def observe(data, launch):
            result = plan.run(data, launch)
            frames.append((data, result))
            return result

        return replace(plan, run=observe)

    def outer(model, data, name, *, device):
        result = segment(model, data, name, device=device)
        if name == 'solve_newton':
            frames.append((data, result))
        return result

    def inner(leaf, data, launch, **ports):
        result = bind(leaf, data, launch, **ports)
        if leaf.segment == 'solve_newton':
            frames.append((data, data.replace(**result)))
        if leaf.segment == 'rk4_commit':
            commits.append((data.qacc_warmstart.copy(), ports['previous_qacc'].copy(), result))
        return result

    monkeypatch.setattr(solve_cg, 'build', cg_plan)
    monkeypatch.setattr(launcher, 'run_segment', outer)
    monkeypatch.setattr(_rk4_plan, '_bind', inner)
    return frames, commits


@pytest.mark.simulator
@pytest.mark.parametrize('enabled', [True, False])
def test_sim_commit(monkeypatch, solver, enabled):
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm, sources, model, data = _batch(solver, enabled, np.float32)
    table = metrics.Tolerances.load()
    frames, commits = _sim_trace(monkeypatch)
    history = data.qacc_warmstart.copy()
    stages = list(zip(*(lineage._reference(mjm, source) for source in sources), strict=True))
    with _testing.simulator_only():
        final = launcher.run_plan(model, data, device='sim')
        launcher.run_plan(model, final, device='sim', nstep=0)
    (before, rates, outputs), = commits
    np.testing.assert_array_equal(before, history)
    solutions = [result.qacc for _, result in frames[:4]]
    np.testing.assert_array_equal(rates, np.stack(solutions, axis=1))
    np.testing.assert_array_equal(outputs['qacc_warmstart'], solutions[-1])
    _commit(final, solutions)
    lineage._fields(final, sources, ('qacc',), 'forward')
    lineage._fields(final, sources, ('qacc_warmstart',), 'integrate_euler')
    stages.append([lineage._reference(mjm, source)[0] for source in sources])
    for index, (states, (entry, result)) in enumerate(zip(stages, frames, strict=True)):
        lineage._fields(entry, states, lineage.STATE, 'integrate_rk4')
        for state in (entry, result):
            np.testing.assert_array_equal(state.qacc_warmstart, history if index < 4 else solutions[-1])
        for lane, source in enumerate(states):
            mjref.round_data_f32(source)
            active = entry.efc_active[lane].astype(bool)
            assert active.sum() == source.nefc
            checks = metrics.check_solve(mjm, source, f'{solver}@training', table, 'kernel',
                                         qacc=result.qacc[lane], qfrc_constraint=result.qfrc_constraint[lane],
                                         efc_force=result.efc_force[lane, active])
            for check in checks:
                assert check.ok, f'lane {lane}: {check.line()}'


@pytest.mark.parametrize('enabled', [True, False])
@pytest.mark.parametrize('dtype,count', [(np.float64, 7), (np.float32, 129)])
def test_two_step_consumers(solver, enabled, dtype, count):
    from tests.support.mujoco_reference import metrics

    mjm, sources, model, data = _batch(solver, enabled, dtype, count)
    table = metrics.Tolerances.load()
    history = data.qacc_warmstart.copy()
    for step in range(2):
        stages = zip(*(lineage._reference(mjm, source) for source in sources), strict=True)
        frames, final = lineage._trace(
            solver, lambda initial=data: launcher.run_plan(model, initial, device='reference'))
        if not enabled:
            for frame in frames:
                _cold_start(frame)
        selected = [lineage._check_stage(mjm, states, frame, history, enabled, f'{solver}@training', table)
                    for states, frame in zip(stages, frames, strict=True)]
        if not step:
            assert history[4, 0] == 0 and history[0, 0] != 0
            assert selected[0][0] == enabled and not selected[0][5]
            assert not selected[1][2] and selected[2][2] == enabled
            if not enabled:
                for frame in frames:
                    for field in ('qacc', 'efc_force', 'qfrc_constraint'):
                        values = getattr(frame.exit, field)
                        np.testing.assert_array_equal(values[:2], values[4:6])
        elif enabled:
            assert selected[0].any()
        solutions = [frame.exit.qacc for frame in frames]
        _commit(final, solutions)
        lineage._fields(final, sources, lineage.STATE, 'integrate_rk4')
        lineage._fields(final, sources, ('qacc',), 'forward')
        lineage._fields(final, sources, ('qacc_warmstart',), 'integrate_euler')
        np.testing.assert_array_equal(data.qacc_warmstart, history)
        history = solutions[-1].copy()
        data = final


@pytest.mark.parametrize('stage', [1, 2])
def test_reject_half_step_commit(monkeypatch, solver, stage):
    _, _, model, initial = _batch(solver, True, np.float64)
    run = integrate_rk4.run

    def corrupt(model, data, *, forward):
        intermediates = []

        def observe(dynamics, state):
            result = forward(dynamics, state)
            intermediates.append(result.qacc.copy())
            return result

        result = run(model, data, forward=observe)
        return result.replace(qacc_warmstart=intermediates[stage - 1])

    monkeypatch.setattr(integrate_rk4, 'run', corrupt)
    frames, wrong = lineage._trace(solver, lambda: launcher.run_plan(model, initial, device='reference'))
    solutions = [frame.exit.qacc for frame in frames]
    with pytest.raises(AssertionError, match='physical commit'):
        _commit(wrong, solutions)

    def next_entry(data):
        entries, _ = lineage._trace(solver, lambda: launcher.run_plan(model, data, device='reference', nstep=0))
        entry, = entries
        return entry

    bad = next_entry(wrong)
    good = next_entry(wrong.replace(qacc_warmstart=solutions[-1]))
    np.testing.assert_array_equal(bad.candidates[1], solutions[stage])
    np.testing.assert_array_equal(good.candidates[1], solutions[-1])
    assert np.any(bad.start != good.start)


def test_reject_disabled_read(monkeypatch, solver):
    _, _, cold, data = _batch(solver, False, np.float64)
    _, _, warm, _ = _batch(solver, True, np.float64)
    module = getattr(lineage, solver)
    init = module.init
    monkeypatch.setattr(module, 'init', lambda model, state: init(warm, state))
    frames, _ = lineage._trace(solver, lambda: launcher.run_plan(cold, data, device='reference'))
    assert len(frames) == 4
    assert np.any(frames[0].start != frames[0].entry.qacc_smooth)
    for frame in frames:
        np.testing.assert_array_equal(frame.candidates[1], data.qacc_warmstart)
        with pytest.raises(AssertionError, match='disabled warm candidate'):
            _cold_start(frame)
