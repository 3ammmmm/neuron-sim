from pathlib import Path

import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.solver.core.test_elliptic_search_delta import _middle_endpoint, elliptic_search_trial


def _run(fields, level, artifacts):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import elliptic_trial_delta as _elliptic_trial_delta
    from tests.support import kernel_contract_checks as _testing

    nenv = len(fields[0])
    group = (nenv + 127) // 128
    cx = _conv.Context(group)
    inputs = [cx.temp(field.shape[1], 1) for field in fields]
    result = _elliptic_trial_delta.emit(cx, *inputs).slot
    assert cx.live == 4 * group * (sum(field.shape[1] for field in fields) + 1)
    assert cx.peak <= _conv.CAPACITY
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(residual, jv, friction, mu, weight, alpha):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((residual, jv, friction, mu, weight, alpha)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        out = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[result])
        return out

    indices = np.arange(128 * group)
    indices[nenv:] = 0
    args = [field[indices].reshape(128, group, -1, 1) for field in fields]
    if level == 'nki':
        with _testing.simulator_only():
            out = nki.simulate(kernel)(*args)
    else:
        from tests.support import compiled

        compiler = compiled.fresh()
        neff, out = compiler.compile_trn2(kernel, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    assert out.shape == (128, group, 1, 1) and out.dtype == np.float32
    return out.reshape(-1)[:nenv]


def _compare(actual, reference):
    assert_fields({'solver_cost': actual}, {'solver_cost': reference}, 'solve_newton@training', dtype=np.float32)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('sign,step,nenv', [(1, 0., 1), (1, .5, 7), (-1, .5, 129)], ids=['zero', 'forward', 'reverse'])
def test_search_trial(sign, step, nenv, level, tmp_path):
    trial = elliptic_search_trial(np.float32, sign, step)
    data = trial.data
    start = init_context(trial.model, data, trial.start)
    displacement = trial.step * trial.direction
    end = init_context(trial.model, data, trial.start + displacement)
    jv = np.einsum('erv,ev->er', data.efc_J, trial.direction)
    friction = data.contact_friction[:, 0, :2]
    mu = friction[:, :1] / np.float32(np.sqrt(trial.model.opt.impratio))
    fields = start.Jaref, jv, friction, mu, data.efc_D[:, :1], np.full_like(mu, step)
    lanes = np.arange(nenv) % len(mu)
    batch = [field[lanes] for field in fields]
    fixture_lanes = slice(None, -2 if step else None)
    mass_change = 0.5 * displacement[lanes, 0]**2
    if step != 0:
        batch[0][-2, 2] = -0.5 * step * batch[1][-2, 2]
        batch[1][-1, 1:] = 0.
    rows = _run(batch, level, tmp_path)
    total = rows + mass_change
    observed = total[fixture_lanes]
    reference = trial.delta[lanes[fixture_lanes]]
    _compare(observed, reference)
    _compare(observed, (end.cost - start.cost)[lanes[fixture_lanes]])
    np.testing.assert_array_equal(np.sign(observed), np.sign(reference))
    if step == 0:
        np.testing.assert_array_equal(rows, 0.)
    else:
        assert observed.min() < 0 < observed.max()
        np.testing.assert_array_equal(rows[-2:], 0.)
        np.testing.assert_array_equal(total[-2:], mass_change[-2:])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_vary_contact_parameters(level, tmp_path):
    residual = np.array([[-2, 4, 8], [1, -9, 3], [-1, 3, -12]], np.float32)
    jv = np.array([[1, -2, 3], [2, -1, -3], [1, 5, -1]], np.float32)
    friction = np.array([[.5, 2], [2, .75], [.25, 1.5]], np.float32)
    mu, weight, alpha = np.array([[.5, 1.5, .75], [13000, 17000, 23000], [.5, -.25, 0]], np.float32)[:, :, None]
    rows = _run((residual, jv, friction, mu, weight, alpha), level, tmp_path)

    def endpoint(values):
        return _middle_endpoint(values.astype(np.float64), friction, mu[:, 0].astype(np.float64), weight[:, 0])[0]

    _compare(rows, endpoint(residual + alpha * jv) - endpoint(residual))
