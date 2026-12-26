"""Two contact steps from a single state-only boxstack load."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.launcher import run_segment
from tests.support.cases.cases import rebuild
from tests.runtime.test_boxstack_cg_step import CG, RECIPE, TABLE, metrics, mjref, runner

SEGMENTS = ('kinematics', 'com_pos', 'camlight', 'crb', 'factor_m', 'contact_assemble', 'constraint_assemble',
            'com_vel', 'passive', 'rne', 'acceleration', 'solve_cg', 'integrate_euler')
FIELDS = ('qpos', 'qvel')


@pytest.fixture(scope='module', params=['training', 'validation'])
def mode(request):
    return request.param


@pytest.fixture(scope='module', params=[np.float64, np.float32])
def trajectory(request, mode):
    original, initial = rebuild(RECIPE)
    mjm = mjref.with_options(original, CG.variants[mode])
    start = runner.state_only(mjm, initial)
    model = loader.put_model(mjm).cast(request.param)
    data = loader.put_data(mjm, [start], model, request.param)
    reference = runner.state_only(mjm, start)
    steps = []
    for _ in range(2):
        mujoco.mj_step(mjm, reference)
        assert not reference.warning.number.any() and (reference.contact.efc_address >= 0).any()
        for segment in SEGMENTS:
            data = run_segment(model, data, segment, device='reference')
        actual = {field: getattr(data, field).copy() for field in FIELDS}
        assert all(value.dtype == request.param for value in actual.values())
        expected = {field: np.stack([getattr(reference, field)]) for field in FIELDS}
        steps.append((actual, expected))
    return steps


def _compare(field, actual, expected):
    dtype = actual[field].dtype
    return metrics.check_array(field, actual[field], expected[field], *TABLE.lookup('step', field, dtype.name), dtype)


@pytest.mark.parametrize('step', [1, 2])
@pytest.mark.parametrize('field', FIELDS)
def test_step_field(trajectory, step, field):
    check = _compare(field, *trajectory[step - 1])
    assert check.ok, check.line()


def test_first_velocity_is_not_second(trajectory):
    first, second = trajectory
    check = _compare('qvel', first[0], second[1])
    assert not check.ok and np.isfinite(check.err) and check.err > check.tol, check.line()
