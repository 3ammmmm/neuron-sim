from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from tests.chip.solver.test_cg_next_direction import compile_probe, metrics, problem

pytestmark = pytest.mark.chip

SCALES = (1, 1 / 16, 32)
CASES = {
    'positive': ((-2, 1), (2, -1), 1),
    'negative': ((4, 1), (2, -1), 1),
    'bound': ((128, 3), (2, 0), 1),
    'zero': ((2, 2), (2, -1), 1),
    'tiny': ((2**-55, 1), (2, 0), 2**-58),
    'reverse': ((-2, 1), (2, -1), -1),
}


def history(mass, case, scale):
    endpoint, base, step = CASES[case]
    search = np.array(base, dtype=float) * scale
    alpha = step / scale
    start = endpoint - alpha * search
    grad, old = mass @ endpoint, mass @ start
    pre, previous = np.linalg.solve(mass, np.column_stack((grad, old))).T
    return start, alpha, dict(grad=grad, gradold=old, Mgrad=pre, Mgradold=previous, search=search)


def reconstruct(grad, gradold, Mgrad, Mgradold, search):
    delta = grad - gradold
    dy = float(search @ delta)
    lower = -1 / max(mujoco.mjMINVAL, np.linalg.norm(search) * min(.01, np.linalg.norm(grad)))
    raw = None
    if dy < mujoco.mjMINVAL:
        beta = 0.
    else:
        correction = 2 * (search @ grad) / dy
        raw = float(delta @ (Mgrad - correction * (Mgrad - Mgradold)) / dy)
        beta = max(raw, lower)
    return dict(dy=dy, raw=raw, lower=float(lower), beta=float(beta), contribution=(beta * search).tolist())


def launch(probe, rows):
    from neuron_sim.runtime import device as _device

    kernel = probe.kernel
    columns = {name: np.array([fields[name] for _, _, fields in rows], np.float32) for name in kernel.reads}
    batches = kernel.batches(SimpleNamespace(nenv=len(rows), **columns))
    probe.bind(*(np.concatenate(parts) for parts in zip(*batches, strict=True)))
    state = replace(probe.view._data, nenv=len(rows))
    events = []
    _device._launch(probe, state, kernel, events)
    assert [event['nenv'] for event in events] == [min(128, len(rows) - pos) for pos in range(0, len(rows), 128)]
    for event in events:
        assert event['executed'] == 'chip' and event['kernel'] == 'cg_next_direction'
        assert np.isfinite(event['seconds']) and event['seconds'] > 0
    for name in kernel.reads:
        actual = _device.read_field(state, name)[:, 0, :, 0]
        np.testing.assert_array_equal(actual, [fields[name] for _, _, fields in rows])
    beta, direction = (_device.read_field(state, name) for name in kernel.writes)
    assert beta.dtype == direction.dtype == np.float32
    assert beta.shape == (len(rows), 1, 1, 1) and direction.shape == (len(rows), 1, 2, 1)
    return events, beta.ravel(), direction[:, 0, :, 0]


def check_row(model, data, table, row, beta, direction):
    start, alpha, fields = row
    assert alpha != 0
    ref = reconstruct(**fields)
    args = (model, data, start, fields['search'], fields['gradold'], fields['Mgradold'], alpha,
            'solve_cg@training', table, 'kernel')
    checks = metrics.check_cg_direction(*args, grad=fields['grad'], Mgrad=fields['Mgrad'], search=direction)
    assert {item.field for item in checks} == {'cg:grad', 'cg:Mgrad', 'cg:search'}
    for item in checks:
        assert item.ok, item.line()
    result, = (item for item in checks if item.field == 'cg:search')
    assert beta == ref['beta']
    contribution = direction + fields['Mgrad']
    np.testing.assert_array_equal(contribution, ref['contribution'])
    assert direction @ fields['grad'] < 0
    faults = {}
    steepest = -fields['Mgrad']
    if beta:
        faults['omit'] = steepest
        faults['wrong_scale'] = steepest + beta * (2 * fields['search'])
    elif ref['dy'] < mujoco.mjMINVAL:
        faults['keep_on_restart'] = steepest + fields['search']
    else:
        faults['leak_on_zero'] = steepest + fields['search']
    for name, wrong in faults.items():
        bad, = metrics.check_cg_direction(*args, search=wrong)
        assert not bad.ok and np.isfinite(bad.err), (name, bad.line())
    return dict(alpha=alpha, search=fields['search'].tolist(), reference=ref,
                chip_beta=float(beta), chip_search=direction.tolist(),
                chip_contribution=contribution.tolist(), error=result.err, tolerance=result.tol, rejected=list(faults))


def measure():
    model, data, table = problem('ordinary')
    mass = np.empty((2, 2))
    mujoco.mj_fullM(model, data, mass)
    probe = compile_probe(1)
    grid = [(case, scale) for scale in SCALES for case in CASES]
    records = {case: {} for case in CASES}
    runs = []
    for size in (1, 7, 129):
        labels = [grid[index % len(grid)] for index in range(size)]
        rows = [history(mass, *label) for label in labels]
        events, betas, directions = launch(probe, rows)
        runs.append(dict(nenv=size, launches=events))
        for (case, scale), row, beta, direction in zip(labels, rows, betas, directions, strict=True):
            record = check_row(model, data, table, row, beta, direction)
            assert records[case].setdefault(str(scale), record) == record
    return dict(target='trn2', dtype='float32', mass=mass.tolist(), runs=runs, cases=records,
                instructions=probe.stats['instructions'],
                sbuf_bytes_per_partition=probe.stats['sbuf_bytes_per_partition'])


@pytest.fixture(scope='module')
def measured():
    return measure()


@pytest.mark.parametrize('case', CASES)
def test_scaled_history(measured, case):
    records = measured['cases'][case]
    base = records['1']
    for scale in SCALES:
        current = records[str(scale)]
        ref = current['reference']
        np.testing.assert_array_equal(current['search'], scale * np.array(base['search']))
        assert current['alpha'] * scale == base['alpha']
        assert current['chip_beta'] * scale == base['chip_beta']
        assert current['chip_contribution'] == base['chip_contribution']
        assert current['chip_search'] == base['chip_search']
        if case in ('tiny', 'reverse'):
            assert ref['dy'] < mujoco.mjMINVAL and ref['raw'] is None and current['chip_beta'] == 0
            assert (ref['dy'] > 0) == (case == 'tiny')
        elif case == 'zero':
            assert ref['dy'] > 0 and ref['raw'] == current['chip_beta'] == 0
        elif case == 'bound':
            assert ref['raw'] < ref['lower'] == current['chip_beta'] < 0
        else:
            assert ref['lower'] < ref['raw'] == current['chip_beta'] != 0
            assert (current['chip_beta'] > 0) == (case == 'positive')
