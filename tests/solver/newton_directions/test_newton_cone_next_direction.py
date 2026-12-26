# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
"""Kernel replay of the two Newton cone direction witnesses, including independent single-source swaps."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.solver.core.solver_common.reference import update_constraint
from neuron_sim.solver.linesearch.trial_row_residual.reference import trial_row_residual
from neuron_sim.solver.newton.newton_commit_point.reference import newton_commit_point
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.newton.newton_mass_elliptic import mass_elliptic
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from tests.constraint.core.test_efc_jac import compile_program
from tests.primitives.test_chol import check_residual
from tests.solver.core.test_newton_cone_cross_term import rebuild_cone
from tests.solver.newton_directions.test_newton_cone_direction import reference


def replay(model, data, base, search, rate, step):
    alpha = np.array([step], dtype=np.float32)
    point = newton_commit_point(model, data, data.qacc, search, alpha)
    grad = newton_generalized_gradient(model, data, point.qacc, point.efc_force).grad
    jar = trial_row_residual(base.Jaref, rate, alpha, data.efc_active)
    ctx = update_constraint(model, data, replace(base, Jaref=jar))
    return point, grad, mass_elliptic(model, data, ctx)


@pytest.mark.parametrize('level', [pytest.param('sim', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_direction(count, level, tmp_path, monkeypatch):
    from neuron_sim.solver.newton_directions import newton_cone_next_direction as kernel
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import metrics

    mjm, source, model, data, base = rebuild_cone(np.float32)
    search = np.array([[0, -4, 0, 0, 0, 0]], np.float32)
    rate = (data.efc_J @ search[..., None])[..., 0]
    group = (count + 127) // 128
    program = kernel.build(model, group, record_count=3)
    steps = np.array([[0, .75, 1.25], [0, .25, 1.125]], np.float32)
    banks = [[replay(model, data, base, search, rate, step) for step in track] for track in steps]
    lanes = np.arange(128 * group) % count
    trace = lanes % 2
    adopted = np.take([1, 1, 2, 0, 1, 1], lanes % 6)
    bad_grad, bad_curve = lanes % 6 == 4, lanes % 6 == 5
    alpha = steps[trace].copy()
    acc = np.array([[point.qacc[0] for point, _, _ in bank] for bank in banks])[trace]
    force = np.array([[point.efc_force[0] for point, _, _ in bank] for bank in banks])[trace]
    acc[bad_grad, 1], force[bad_grad, 1] = acc[bad_grad, -1], force[bad_grad, -1]
    alpha[bad_curve, 1] = alpha[bad_curve, -1]
    values = (adopted, alpha, acc, force, data.M, data.qfrc_smooth, base.Jaref, rate, data.efc_active,
              data.efc_D, base.fri[:, 0, :3], data.efc_J)
    args = tuple(np.ascontiguousarray(np.broadcast_to(value, (len(lanes), *value.shape[1:])), dtype).reshape(shape)
                 for value, shape, dtype in zip(values, program.shapes, program.dtypes, strict=True))
    if level == 'sim':
        with _testing.simulator_only():
            result = program.simulate_batch(*args)
    else:
        result, _, stats = compile_program(program, args, tmp_path)
    assert result.shape == (128, group, model.nv) and result.dtype == np.float32
    got = result.reshape(-1, model.nv)[:count]
    tolerances = metrics.Tolerances.load()

    def score(point, direction, precision):
        field, = metrics.check_newton_direction(mjm, source, point, 'solve_newton@training', tolerances,
                                               precision, search=direction)
        assert field.field == 'newton:search'
        return field

    for case in np.unique(lanes[:count] % 6):
        selected = got[lanes[:count] % 6 == case]
        lane = int(case)
        bank = banks[trace[lane]]
        index = adopted[lane]
        grad = bank[-1 if bad_grad[lane] else index][1]
        hessian = bank[-1 if bad_curve[lane] else index][2]
        point, good_grad, good_hessian = bank[index]
        qacc = point.qacc[0]
        expected = reference(mjm, source, qacc)[0]
        numpy_ref = newton_direction(good_hessian, good_grad)[0]
        for direction, precision in ((expected, 'float64'), (numpy_ref, 'float32')):
            field = score(qacc, direction, precision)
            assert field.ok, field.line()
        stale = bad_grad[lane] or bad_curve[lane]
        for direction in selected:
            check_residual(hessian, direction[None, :, None], -grad[..., None], 'kernel')
            field = score(qacc, direction, 'kernel')
            assert np.isfinite(field.err) and field.ok != stale, (case, field.line())


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.solver.newton_directions import newton_cone_next_direction as kernel
    from tests.support import kernel_contract_checks as _testing

    [_testing.check_capacity(kernel.BINDING.segment, 'humanoid', group) for group in (1, 2, 4)]
