from dataclasses import dataclass

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_newton_linesearch_budget import problem, replay


@dataclass
class Witness:
    points: list
    selected: int
    start: float
    direction: float
    row_terms: object
    solved: object


def witness(budget, equality):
    (_, _, ctx), model, source, point, row_terms = problem(budget, equality)
    points = []

    def evaluate(alpha):
        points.append(point(alpha))
        return points[-1]

    direction = ctx.search.item()
    trace, _, selected = replay(evaluate, budget, model.opt.tolerance * model.opt.ls_tolerance * abs(direction))
    assert len(trace) == len(points)
    index, = (index for index, record in enumerate(points) if record is selected)
    solved, = testing.staged(model, [source], 'mj_fwdConstraint')
    if index:
        assert solved.solver[0].neval == len(points)
    return Witness(points, index, source.qacc_smooth.item(), direction, row_terms, solved)


def launch(cost, slope, lengths, level, folder):
    from neuron_sim.solver.linesearch import ls_budget_exit_index as selection
    from tests.support import kernel_contract_checks as _testing

    count = len(lengths)
    group = (count + 127) // 128
    model = mujoco.MjModel.from_xml_string(f'<mujoco><option ls_iterations="{len(cost[0])}"/></mujoco>')
    kernel = selection.build(loader.put_model(model), group)
    lanes = np.arange(128 * group) % count
    args = tuple(np.asarray(data, dtype)[lanes].reshape(shape) for data, shape, dtype in
                 zip((cost, slope, lengths), kernel.shapes, kernel.dtypes, strict=True))
    if level == 'nki':
        with _testing.simulator_only():
            result = kernel.simulate_batch(*args)
    else:
        result, _, _ = compile_program(kernel, args, folder)
    assert result.shape == args[-1].shape and result.dtype == np.int32
    return result.reshape(-1)[:count]


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_replay(count, level, tmp_path):
    reject, secant, early = witness(2, False), witness(3, False), witness(3, True)
    assert reject.points == secant.points[:2]
    cases = (reject, secant, early)
    batch = [cases[index % len(cases)] for index in range(count)]
    records = [secant.points if case is reject else case.points for case in batch]
    cost = [[point.delta for point in row] + [-8.] * (4 - len(row)) for row in records]
    slope = [[point.slope for point in row] + [0.] * (4 - len(row)) for row in records]
    indices = launch(cost, slope, [len(case.points) for case in batch], level, tmp_path)
    np.testing.assert_array_equal(indices, [case.selected for case in batch])
    for case, index in zip(batch, indices, strict=True):
        selected = case.points[index]
        qacc = np.float32(case.start) + np.float32(selected.alpha) * np.float32(case.direction)
        force = -case.row_terms(qacc)[1]
        assert case.solved.solver_niter[0] == int(index != 0)
        testing.assert_fields({'qacc': np.array([qacc]), 'efc_force': np.array([force], np.float32),
                               'solver_cost': np.array(-selected.delta, np.float32)},
                              {'qacc': case.solved.qacc, 'efc_force': case.solved.efc_force,
                               'solver_cost': case.solved.solver[0].improvement if index else 0.},
                              'solve_newton@training', dtype=np.float32)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_bracket_endpoints(level, tmp_path):
    """Cost ties (flatter left, flatter right, left on full tie), stalled retry, earlier best, undershoot."""
    cost = [[0, -1, -1, -8]] * 3 + [[0, -1, -2, -4], [0, -1, -3, -2], [0, -1, -2, -3]]
    slope = [[-4, 2, -1, 0], [-4, 1, -2, 0], [-4, 1, -1, 0],
             [-4, 2, -1, -2], [-4, 3, -2, 1], [-4, -3, -2, -1]]
    indices = launch(cost, slope, [3, 3, 3, 4, 4, 4], level, tmp_path)
    np.testing.assert_array_equal(indices, [2, 1, 2, 2, 2, 3])


@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.linesearch import ls_budget_exit_index as selection
    from tests.support import kernel_contract_checks as _testing

    segment = selection.BINDING.segment
    assert _testing.check_compiles(segment, 'arm') > 0
    for group in (1, 2, 4):
        assert _testing.check_capacity(segment, 'arm', group) > 0
