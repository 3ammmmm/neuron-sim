"""Accepted points, replayed from resident budget records on both kernel levels."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.solver.core.solver_common.reference import update_constraint
from neuron_sim.solver.linesearch.trial_row_residual.reference import trial_row_residual
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_newton_accepted_cone_curvature_reference import c_force
from tests.solver.core.test_newton_cone_cross_term import DIRECTIONS, rebuild_cone


def force_check(field, actual, expected):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields('solve_newton@training', '*', {field: actual}, {field: expected})


def slope_at(mjm, source, row, direction):
    offset = direction / 32
    return (c_force(mjm, source, row + offset) - c_force(mjm, source, row - offset)) * 16


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['sim', 'compiled'])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_accepted_matrix(level, count, tmp_path):
    from neuron_sim.solver.newton import newton_accepted_cone_curvature as accepted
    from tests.support import kernel_contract_checks as _testing

    mjm, source, model, data, base = rebuild_cone(np.float32)
    model = replace(model, opt=replace(model.opt, ls_iterations=4))
    group = (count + 127) // 128
    kernel = accepted.build(model, group)
    rate = np.array([[0., -4., 0.]], np.float32)
    cases = np.arange(count) % 5
    steps = np.array([[0., .5, 1.25, .625], [0., .25, 1.125, .875], [0., .5, 1.25, .125],
                      [0., .5, 1.25, 1.125], [0., .5, 1.25, .625]], np.float32)
    minimum = steps[:, -1:]
    costs = steps * (steps - 2 * minimum)
    slopes = 2 * (steps - minimum)
    lanes = cases[np.arange(128 * group) % count]
    values = (steps[lanes], costs[lanes], slopes[lanes], np.where(lanes == 4, 4, 3), base.Jaref, rate,
              data.efc_active, data.efc_D, base.fri[:, 0, :3], data.efc_J)
    args = tuple(np.ascontiguousarray(np.broadcast_to(value, (len(lanes), *value.shape[1:])), dtype).reshape(shape)
                 for value, shape, dtype in zip(values, kernel.shapes, kernel.dtypes, strict=True))
    if level == 'sim':
        with _testing.simulator_only():
            result = kernel.simulate_batch(*args)
    else:
        result, _, _ = compile_program(kernel, args, tmp_path)
    matrix = result.reshape(-1, model.nv, model.nv)[:count]

    jac = data.efc_J[0]
    translation = jac[:, :3]
    for case, alpha in enumerate((.5, 1.125, 0., 1.25, .625)):
        selected = matrix[cases == case]
        if not len(selected):
            continue
        jar = trial_row_residual(base.Jaref, rate, np.array([alpha], np.float32), data.efc_active)
        ctx = update_constraint(model, data, replace(base, Jaref=jar))
        block = ctx.h[0, 0, :3, :3] + np.diag(ctx.active[0] * data.efc_D[0])
        expected = jac.T @ block @ jac
        for axis in range(model.nv):
            force_check('qfrc_constraint', -selected[:, :, axis], np.tile(-expected[:, axis], (len(selected), 1)))
            row_force = -(translation @ selected[:, :3, axis, None])[..., 0]
            force_check('efc_force', row_force, np.tile(-(block @ jac[:, axis]), (len(selected), 1)))
        np.testing.assert_array_equal(selected[:, expected == 0], 0.)

        for direction in DIRECTIONS:
            delta = np.asarray(direction)
            c_slope = slope_at(mjm, source, jar[0], delta)
            response = -(translation @ selected[:, :3, :3] @ translation.T @ delta.astype(np.float32))
            force_check('efc_force', response, np.tile(c_slope.astype(np.float32), (len(selected), 1)))
            if case == 0 and direction == DIRECTIONS[0]:
                last_slope = slope_at(mjm, source, base.Jaref[0] + steps[case, 2] * rate[0], delta)
                assert last_slope[0] < 0 < c_slope[0]
                assert np.all(response[:, 0] > 0)
    if count >= 4:
        assert np.any(matrix[0] * matrix[3] < 0)


@pytest.mark.simulator
def test_resident_ownership():
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import newton_accepted_cone_curvature as accepted

    cx = _conv.Context(2)
    inputs = [cx.temp(6, 1) for _ in range(3)] + [cx.temp(1, 1, nl.int32)]
    inputs += [cx.temp(8, 1, dtype) for dtype in (nl.float32, nl.float32, nl.int32, nl.float32, nl.float32)]
    inputs.append(cx.temp(8, 7))
    before = cx.live
    result = accepted.emit(cx, *(tile.rows(2, 4) for tile in inputs[:3]), inputs[3],
                           *(tile.rows(1, 6) for tile in inputs[4:]))
    assert result.shape == (7, 7) and cx.instructions['DMA'] == 0
    cx.release(result)
    assert cx.live == before and all(tile.slot not in cx.free for tile in inputs)


@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.newton import newton_accepted_cone_curvature as accepted
    from tests.support import kernel_contract_checks as _testing

    name = accepted.BINDING.segment
    peaks = [_testing.check_capacity(name, 'humanoid', group) for group in (1, 2, 4)]
    assert peaks == [peaks[0] * group for group in (1, 2, 4)]
    _testing.check_compiles(name, 'humanoid')
