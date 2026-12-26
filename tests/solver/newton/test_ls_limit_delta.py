from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.solver.linesearch.search_limit_delta import limit_delta


def _rows(nenv):
    if nenv == 1:
        start, direction, alpha = [-1], [1], [2**-27]
    elif nenv == 7:
        start, direction = [-2, 1, -3, 2, -1, -2, 0], [6, -4, 2, -1, -3, 4, -2]
        alpha = [0.5, 1, 1, 0.5, 1, 0.5, 0.25]
    else:
        rng = np.random.default_rng(168)
        start, direction, alpha = rng.uniform(-2, 2, size=(3, nenv))
        start[-1], direction[-1], alpha[-1] = -3., 1., 0.
    weight = np.arange(1, nenv + 1) + 0.25
    return tuple(np.asarray(field, np.float32) for field in (start, direction, weight, alpha))


def _mujoco_delta(start, direction, weight, alpha):
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
      <joint type="slide" range="0 1"/><geom size=".1"/>
    </body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    data.qpos[:] = -0.01
    mujoco.mj_forward(model, data)
    assert data.nefc == 1 and data.efc_type[0] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
    cost = np.empty(1)

    def row_cost(residual):
        mujoco.mj_constraintUpdate(model, data, np.array([residual]), cost)
        return cost[0]

    end = start.astype(np.float64) + direction.astype(np.float64) * alpha.astype(np.float64)
    expected = np.empty(start.size)
    for index in range(start.size):
        data.efc_D[0] = weight[index]
        expected[index] = row_cost(end[index]) - row_cost(np.float64(start[index]))
    return expected


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_row_delta(nenv, compiled, tmp_path, monkeypatch):
    from neuron_sim.solver.newton import ls_limit_delta as _ls_limit_delta
    from tests.support import kernel_contract_checks as _testing

    fields = _rows(nenv)
    group = (nenv + 127) // 128
    kernel = _ls_limit_delta.build(G=group)
    args = [np.pad(field, (0, 128 * group - nenv)).reshape(shape)
            for field, shape in zip(fields, kernel.shapes, strict=True)]
    if compiled:
        from tests.support.compiled import compile_trn2

        neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            result = kernel.simulate_batch(*args)
    assert result.shape == args[0].shape and result.dtype == np.float32
    actual = result.ravel()[:nenv]
    segment, field = 'solve_newton@training', 'solver_cost'
    numpy_ref = limit_delta(*fields)
    _testing.assert_kernel_fields(segment, '*', {field: actual}, {field: numpy_ref})

    from tests.support.mujoco_reference.metrics import Tolerances, check_array

    expected = _mujoco_delta(*fields)
    floor, tolerance = Tolerances.load().for_model('*').lookup(segment, field, 'float32')
    comparison = check_array(field, actual, expected, floor, tolerance, np.float32)
    assert comparison.ok, comparison.line()
    np.testing.assert_array_equal(np.sign(actual), np.sign(expected))
    if nenv in (1, 7):
        np.testing.assert_array_equal(actual, expected.astype(np.float32))


@pytest.mark.simulator
@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.newton import ls_limit_delta as _ls_limit_delta
    from tests.support import kernel_contract_checks as _testing

    segment = _ls_limit_delta.BINDING.segment
    assert _testing.check_compiles(segment, 'constraints') > 0
    for group in (1, 2):
        assert _testing.check_capacity(segment, 'constraints', group) == 40 * group
