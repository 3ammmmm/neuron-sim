import numpy as np
import pytest

from neuron_sim.solver.linesearch.ls_elliptic_derivatives import elliptic_derivatives
from neuron_sim.types import make_data_class
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.core.test_elliptic_search_delta import elliptic_search_trial


def witness(components, count):
    trial = elliptic_search_trial(np.float32, 1, .5)
    data = trial.data
    mixed = np.array([1, 1, -1], np.float32)
    start = np.full_like(trial.start, 2)
    direction = trial.direction * np.array([[1], [-.5]], np.float32)
    columns = np.array(components, np.float32)
    jac = np.broadcast_to(columns[None, :, None], data.efc_J.shape)
    friction = data.contact_friction.copy()
    friction[:, 0, :2] = [.5, 2]
    data = data.replace(efc_J=jac, efc_aref=data.efc_aref + start * (columns - mixed), contact_friction=friction)
    residual = start * columns - data.efc_aref
    rate = direction * columns
    mu = friction[:, 0, :1] / np.float32(np.sqrt(trial.model.opt.impratio))
    fields = (residual, rate, friction[:, 0, :2], mu, data.efc_D, data.efc_active[:, :1], np.full_like(mu, trial.step))
    lanes = np.arange(count) % len(rate)

    def project(state, step):
        return np.stack(elliptic_derivatives(trial.model, state, start, direction, step))[:, lanes]

    frozen = jac.copy()
    frozen[:, 1:] = 0
    normal_only = data.replace(efc_J=frozen, efc_aref=start * frozen[:, :, 0] - residual)
    reference = project(data, trial.step)
    alternatives = (project(normal_only, trial.step), project(data, 0),
                    np.broadcast_to(reference[:, :1], reference.shape))
    return trial.model, [field[lanes].astype(np.float32) for field in fields], reference, alternatives


@pytest.fixture
def metrics(monkeypatch):
    from tests.support.mujoco_reference import metrics

    return metrics


def check_derivatives(metrics, fields, values, tier):
    residual, rate, friction, mu, weight, _, alpha = fields
    cone = dict(jaref=residual, jv=rate, D=weight, mu=mu[:, 0], friction=friction)
    assert values.dtype == np.float32 and values.shape == (2, len(alpha))
    results = metrics.check_line_derivatives(alpha[:, 0], tier, slope=values[0], curvature=values[1], cone=cone)
    assert [result.field for result in results] == ['ls_deriv:slope', 'ls_deriv:curvature']
    assert all(result.ok for result in results), [result.line() for result in results]


def evaluate(model, fields, level, tmp_path):
    from neuron_sim.solver.newton import elliptic_linesearch_derivatives as kernel
    from tests.support import kernel_contract_checks as _testing

    count = len(fields[0])
    group = (count + 127) // 128
    program = kernel.build(model, group)
    args = tuple(field[np.arange(128 * group) % count].reshape(shape)
                 for field, shape in zip(fields, program.shapes, strict=True))
    if level == 'nki':
        with _testing.simulator_only():
            outputs = program.simulate_batch(*args)
    else:
        outputs, seconds, counts = compile_program(program, args, tmp_path)
    assert len(outputs) == 2
    for out in outputs:
        assert out.dtype == np.float32 and out.shape == (128, group, 1, 1)
    return np.stack([out.ravel()[:count] for out in outputs])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('components,count', [((0, 1, -1), 1), ((1, 1, -1), 129), ((1, -1, 1), 7)],
                         ids=['tangent', 'mixed', 'reverse-tangent'])
def test_trial(level, components, count, tmp_path, metrics):
    model, fields, reference, alternatives = witness(components, count)
    actual = evaluate(model, fields, level, tmp_path)
    check_derivatives(metrics, fields, reference, 'float32')
    check_derivatives(metrics, fields, actual, 'kernel')
    for wrong in alternatives:
        if not np.array_equal(wrong, reference):
            assert np.max(abs(actual - reference)) < np.max(abs(actual - wrong))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_axis_and_inactive(level, tmp_path, metrics):
    trial = elliptic_search_trial(np.float32, 1, .5)
    end = np.array([[128, 0, 0], [-128, 0, 0], [-2, 3, 4]], np.float32)
    rate = np.array([[1, -2, 3], [-2, 1, 4], [0, 0, 0]], np.float32)
    weight = np.array([[2, 4, 8]] * 3, np.float32)
    step = np.full((3, 1), trial.step, np.float32)
    residual = end - step * rate
    active = np.array([[1], [1], [0]], np.float32)
    friction = np.ones((3, 2), np.float32)
    fields = (residual, rate, friction, np.ones_like(step), weight, active, step)
    rows = dict(efc_J=rate[:, :, None], efc_aref=-residual, efc_D=weight,
                efc_active=np.broadcast_to(active.astype(bool), rate.shape), contact_friction=friction[:, None, :])
    data = make_data_class(rows)(nenv=len(rate), dtype=np.float32, **rows)
    reference = np.stack(elliptic_derivatives(trial.model, data, np.zeros_like(step), np.ones_like(step), step[:, 0]))
    actual = evaluate(trial.model, fields, level, tmp_path)
    check_derivatives(metrics, fields, reference, 'float32')
    check_derivatives(metrics, fields, actual, 'kernel')
    np.testing.assert_array_equal(actual, [[0, 512, 0], [0, 140, 0]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.newton import elliptic_linesearch_derivatives as kernel
    from tests.support import kernel_contract_checks as _testing

    segment = kernel.BINDING.segment
    _testing.check_compiles(segment, 'pendula')
    for group in (1, 2, 4):
        _testing.check_capacity(segment, 'pendula', group)
