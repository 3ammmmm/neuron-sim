from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.solver.linesearch.ls_equality_derivatives import ls_equality_derivatives


def row_inputs(nenv):
    rng = np.random.default_rng(180)
    start, direction, weight, alpha = rng.uniform(-2, 2, (4, nenv)).astype(np.float32)
    weight[:] = abs(weight) + 0.5
    if nenv == 1:
        start[0], direction[0], weight[0], alpha[0] = 0, 1e-9, 1, -1
    else:
        start[:7], weight[:7] = 2, 3
        direction[:7] = -2, -2, 0, -1, 4, 2, 2
        alpha[:7] = 0.5, 1.5, 1.5, 0.5, 0.5, 0.5, -1
    return start, direction, weight, alpha


def mujoco_force(weight, residual):
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
        <joint name="x" type="slide"/><geom size=".1"/></body></worldbody>
        <equality><joint joint1="x"/></equality></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.nefc == 1 and data.efc_type[0] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
    forces = np.empty(residual.size)
    for index, value in enumerate(residual):
        data.efc_D[0] = weight[index]
        mujoco.mj_constraintUpdate(model, data, np.array([value]), None)
        forces[index] = data.efc_force[0]
    return forces


@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_trial_derivatives(nenv, level, monkeypatch, tmp_path):
    from neuron_sim.solver.newton import equality_trial_derivatives as derivatives
    from tests.support import kernel_contract_checks as _testing

    fields = row_inputs(nenv)
    group = (nenv + 127) // 128
    kernel = derivatives.build(G=group)
    args = [np.pad(field, (0, 128 * group - nenv)).reshape(shape)
            for field, shape in zip(fields, kernel.shapes, strict=True)]
    if level == 1:
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        from tests.support.compiled import compile_trn2

        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0

    expected = ls_equality_derivatives(*fields)
    for tile, reference in zip(outputs, expected, strict=True):
        assert tile.shape == args[0].shape
        np.testing.assert_array_equal(tile.ravel()[:nenv], reference, strict=True)
    slope, curvature = (tile.ravel()[:nenv] for tile in outputs)
    start, direction, weight, alpha = fields
    moving = direction != 0
    force = -slope[moving] / direction[moving]
    residual = start + alpha.astype(np.float64) * direction
    for reference in (-expected[0][moving] / direction[moving], mujoco_force(weight[moving], residual[moving])):
        assert_fields({'efc_force': force}, {'efc_force': reference}, 'solve_newton@training', dtype=np.float32)
    if nenv == 1:
        assert slope[0] == -curvature[0] < 0
    else:
        np.testing.assert_array_equal(slope[:7], [-6, 6, 0, -4.5, 48, 18, 0])
        np.testing.assert_array_equal(curvature[:7], [12, 12, 0, 3, 48, 12, 12])


@pytest.mark.simulator
@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.newton import equality_trial_derivatives as derivatives
    from tests.support import kernel_contract_checks as _testing

    segment = derivatives.BINDING.segment
    assert _testing.check_compiles(segment, 'constraints') > 0
    for group in (1, 2, 4):
        assert _testing.check_capacity(segment, 'constraints', group) == 28 * group
