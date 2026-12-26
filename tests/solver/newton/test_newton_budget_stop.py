# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
"""The MuJoCo 4.1.0 friction witness at the fused budget-exit/validation boundary."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.support import fixtures as testing
from tests.solver.core.test_newton_cost_witness import friction_input
from tests.support.cases import accepted_budget_witness as replay
from tests.solver.newton.test_newton_stop_replay import exact, launch
from tests.solver.linesearch.test_newton_accepted_improvement_stop import another_round


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('backend', ['nki', 'trn2'])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_only_last_cost_stops(count, backend, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import newton_budget_stop as _newton_budget_stop, newton_continue as _newton_continue
    from tests.support.mujoco_reference.kernel_compare import metrics

    monkeypatch.setattr(replay, 'problem', friction_input)
    full, short, secant = (replay.accepted_budget_witness(budget) for budget in (4, 2, 3))
    assert full.accepted is not full.last_trial and secant.accepted is secant.last_trial
    cycle = (full, short, full, secant)
    cases = [cycle[lane % len(cycle)] for lane in range(count)]
    model = loader.put_model(full.mjm).cast(np.float32)
    model = replace(model, opt=replace(model.opt, iterations=2))
    data = loader.put_data(full.mjm, [case.source for case in cases], model, np.float32)
    endpoint = init_context(model, data, np.stack([case.accepted.qacc for case in cases]).astype(np.float32))
    group = (count + 127) // 128
    kernel = _newton_budget_stop.build(model, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY

    def column(field):
        return np.array([[getattr(entry.probe, field) for entry in case.evaluations] +
                         [0.] * (model.opt.ls_iterations - len(case.evaluations)) for case in cases], np.float32)

    budget = np.array([len(case.evaluations) for case in cases], np.int32)
    completed = np.ones(count, np.int32)
    completed[2::len(cycle)] = model.opt.iterations
    scale = 1 / data.M[:, 0]
    grad = (endpoint.Ma - data.qfrc_smooth - endpoint.qfrc_constraint)[:, 0]
    assert np.all(np.abs(endpoint.Jaref * data.efc_D) >= data.efc_frictionloss)
    gates = scale, scale * np.abs(grad), 0.5 * scale * grad**2 / data.M[:, 0]
    records = column('alpha'), column('delta'), column('slope')
    operands = (*records, np.zeros_like(records[0], np.int32), budget, *gates, completed)
    index, alpha, delta, normal = launch(kernel, operands, count, backend, tmp_path / 'normal')

    adopted = np.array([case.evaluations.index(case.accepted) for case in cases], np.int32)
    step = np.array([case.accepted.probe.alpha for case in cases], np.float32)
    cost = np.array([case.delta_cost for case in cases], np.float32)
    last = np.array([case.last_trial.probe.delta for case in cases], np.float32)
    assert 0 < -scale[0] * last[0] < model.opt.tolerance < min(-scale[0] * cost[0], gates[1][0], gates[2][0])
    np.testing.assert_array_equal(index, adopted, strict=True)
    exact(metrics, 'alpha', alpha, step)
    exact(metrics, 'delta_cost', delta, cost)
    solved, = testing.staged(full.mjm, [full.source], 'mj_fwdConstraint')
    assert solved.solver[0].neval == len(full.evaluations)
    testing.assert_fields({'solver_cost': delta[0]}, {'solver_cost': -solved.solver[0].improvement},
                          'solve_newton@training', dtype=np.float32)

    remaining = (completed < model.opt.iterations).astype(np.int32)
    control, = launch(_newton_continue.build(model, group), (alpha, last, *gates, remaining), count, backend,
                      tmp_path / 'control')
    for actual, change in ((normal, cost), (control, last)):
        expected = another_round(model, data, endpoint, completed, (step, change))
        np.testing.assert_array_equal(actual, expected.astype(np.int32), strict=True)
    assert normal[0] == 1 and control[0] == 0
    np.testing.assert_array_equal(normal != control, (budget == len(full.evaluations)) & (remaining != 0))
