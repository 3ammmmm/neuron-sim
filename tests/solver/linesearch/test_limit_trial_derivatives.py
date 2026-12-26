from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.solver.linesearch.search_limit_derivatives import limit_derivatives


def _fields(nenv):
    rng = np.random.default_rng(179)
    rows = rng.integers(-16, 17, size=(nenv, 4)).astype(np.float32) / 4
    rows[:, 2:] = np.abs(rows[:, 2:])
    rows[:, 2] += .25
    trials = [(-2, 4, 1.25, .25), (-2, 4, 1.25, .75), (-2, 4, 1.25, .5),
              (1, -4, 2.25, .5), (1, -4, 2.25, 0), (0, -2, 3.25, .25), (-1, 0, 4.25, 1)]
    count = min(len(trials), nenv)
    rows[:count] = trials[:count]
    if nenv > 128:
        rows[-1] = (-3, -2, 5.25, .75)
    return tuple(rows.T)


def _mujoco_row(start, direction, weight, alpha):
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
      <joint type="slide" range="0 1"/><geom size=".1"/>
    </body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    data.qpos[0] = -.125
    mujoco.mj_forward(model, data)
    assert data.nefc == 1 and data.efc_type[0] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
    force, hessian = np.empty((2, start.size))
    residual = start.astype(np.float64) + alpha.astype(np.float64) * direction
    for env, trial in enumerate(residual):
        data.efc_D[0] = weight[env]
        mujoco.mj_constraintUpdate(model, data, np.array([trial]), None)
        force[env] = data.efc_force[0]
        active = data.efc_state[0] == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
        hessian[env] = data.efc_D[0] if active else 0.
    return force, hessian


@pytest.mark.parametrize('compiled', [pytest.param(False, id='nki', marks=pytest.mark.simulator),
                                      pytest.param(True, id='trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_trial_derivatives(nenv, compiled, tmp_path, monkeypatch):
    from neuron_sim.solver.linesearch import limit_trial_derivatives as _limit_trial_derivatives
    from tests.support import kernel_contract_checks as _testing

    fields = _fields(nenv)
    group = (nenv + 127) // 128
    kernel = _limit_trial_derivatives.build(G=group)
    args = [np.pad(field, (0, 128 * group - nenv)).reshape(shape)
            for field, shape in zip(fields, kernel.shapes, strict=True)]
    if compiled:
        from tests.support.compiled import compile_trn2

        neff, results = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            results = kernel.simulate_batch(*args)
    for tile, expected in zip(results, limit_derivatives(*fields), strict=True):
        assert tile.shape == args[0].shape
        np.testing.assert_array_equal(tile.ravel()[:nenv], expected, strict=True)

    slope, curvature = (tile.ravel()[:nenv] for tile in results)
    direction = fields[1]
    force, hessian = _mujoco_row(*fields)
    moving = direction != 0
    testing.assert_fields({'efc_force': -slope[moving] / direction[moving]}, {'efc_force': force[moving]},
                          'solve_newton@training', dtype=np.float32)
    np.testing.assert_array_equal(slope, -force * direction)
    np.testing.assert_array_equal(curvature, direction * hessian * direction)


@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.linesearch import limit_trial_derivatives as _limit_trial_derivatives
    from tests.support import kernel_contract_checks as _testing

    segment = _limit_trial_derivatives.BINDING.segment
    assert _testing.check_compiles(segment, 'constraints') > 0
    for group in (1, 2):
        assert _testing.check_capacity(segment, 'constraints', group) <= 32 * group
