"""Resident Cholesky probes on the two humanoid Newton systems."""

import json
import os
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.primitives.chol import reference as numpy_ref
from tests.chip.primitives.test_chol import _equation as linear_checks
from tests.support import machine
from tests.support.chip_probe import resources
from tests.solver.newton import test_newton_pyramid_curvature_behaviour
from tests.primitives.test_newton_cholesky_compile_preflight import snapshot as snapshot
from tests.primitives.test_newton_cholesky_compile_preflight import systems as systems
from tests.primitives.test_chol import RESIDUAL_ENTRY, _residual_tolerance, check_residual
from tests.support.segment_chip_measure import metrics, segments

pytestmark = pytest.mark.chip

COUNT = 129
PATHS = ('dense', 'direction', 'prefix')
contact_curvature = test_newton_pyramid_curvature_behaviour.snapshot


def _digest(array):
    return sha256(array.tobytes()).hexdigest()


def _inputs(matrix, grad, prefix, pad):
    size = len(grad)
    widths = np.full(COUNT, size, np.int32)
    if prefix:
        widths[:] = np.resize([size, size, 6, 1, 0, size - 1, 9], COUNT)
        widths[-1] = size
    orders = np.stack([np.roll(np.arange(size), shift) for shift in np.arange(COUNT) % 3])
    orders[-1] = np.roll(np.arange(size), -1)
    coeff = matrix[orders[:, :, None], orders[:, None, :]]
    force = grad[orders]
    active = np.arange(size) < widths[:, None]
    coeff[~(active[:, :, None] & active[:, None, :])] = -pad
    force[~active] = pad
    return coeff, force, widths, orders


def _state(kernels, size, count=COUNT):
    from neuron_sim.runtime import device as _device

    state = _device.DeviceData(count, np.float32, {}, {}, {})
    shapes = dict(lower=(size, size), inverse=(size, 1), failed=(1, 1), not_spd=(1, 1),
                  solution=(size, 1), direction=(size,), search=(size, 1), Mgrad=(size, 1))
    for kernel in kernels:
        for name in kernel.writes:
            dtype = np.int32 if name in ('failed', 'not_spd') else np.float32
            state.fields[name] = ((1, *shapes[name]), np.dtype(dtype))
            state.tensors[name] = [None] * len(range(0, count, 128))
    return state


def _write(state, kernels, inputs, padding):
    from neuron_sim.runtime import device as _device

    _, session = _device._runtime()
    coeff, grad, widths, _ = inputs
    fields = dict(matrix=coeff, h=coeff, rhs=-grad, grad=grad, ndof=widths)
    for kernel in kernels:
        for name, shape in zip(kernel.reads, kernel.shapes, strict=True):
            if name not in fields:
                continue
            values = fields[name].reshape(state.nenv, *shape[1:])
            state.fields[name] = (shape[1:], values.dtype)
            batches = state.tensors.setdefault(name, [])
            for index, start in enumerate(range(0, state.nenv, 128)):
                rows = start + np.arange(128)
                rows[rows >= state.nenv] = padding
                batch = np.ascontiguousarray(values[rows])
                if index == len(batches):
                    batches.append(_device._upload_batch(batch, name, None))
                else:
                    session.tensor_write_from_pybuffer(batches[index].tensor_ref, batch, 0)


def _run(model, state, kernels):
    from neuron_sim.runtime import conv as _conv, device as _device

    if len(kernels) == 1:
        result, log = _device.run_segment(model, state, kernels[0].segment)
        assert result is state and log['uploads'] == 0
        launches, allocations = log['launches'], _device.last_allocations()
    else:
        launches = _device._LaunchLog()
        for kernel in kernels:
            _device._launch(model, state, kernel, launches)
        allocations = launches.allocations
    sizes = [min(128, state.nenv - start) for start in range(0, state.nenv, 128)]
    assert [item['nenv'] for item in launches] == sizes * len(kernels)
    allocated = {kernel.segment: kernel.sbuf_allocated for kernel in kernels}
    for launch, allocation in zip(launches, allocations, strict=True):
        assert launch['executed'] == 'chip' and launch['kernel'] == allocation['kernel']
        assert allocation['sbuf_allocated'] == allocated[launch['kernel']]
        assert 0 < allocation['sbuf_allocated'] <= _conv.CAPACITY
    return [item['seconds'] for item in launches], allocations


def _read(state, kernels):
    from neuron_sim.runtime import device as _device

    names = {name for kernel in kernels for name in kernel.reads + kernel.writes}
    return {name: _device.read_field(state, name).reshape(state.nenv, -1) for name in sorted(names)}


def _measure(model, kernels, inputs, state, warm):
    _write(state, kernels, inputs, 0)
    times, allocations = _run(model, state, kernels)
    actual = _read(state, kernels)
    record = dict(nenv=state.nenv, launch_seconds=times, allocations=allocations,
                  sha256={name: _digest(array) for name, array in actual.items()})
    record['tail'] = {name: array[-1, :4].tolist() for name, array in actual.items()}
    if warm:
        _write(state, kernels, inputs, 1)
        resident = tuple(id(tensor) for batch in state.tensors.values() for tensor in batch)
        samples = []
        for _ in range(5):
            started = perf_counter()
            seconds, repeated = _run(model, state, kernels)
            samples.append(dict(wall_seconds=perf_counter() - started, execute_seconds=seconds))
            assert repeated == allocations
        assert resident == tuple(id(tensor) for batch in state.tensors.values() for tensor in batch)
        for name, array in _read(state, kernels).items():
            assert array.tobytes() == actual[name].tobytes(), name
        record.update(warm=samples, resident_bytes=sum(tensor.numpy().nbytes for batches in state.tensors.values()
                                                      for tensor in batches))
    return actual, record


@pytest.fixture(scope='module')
def record(snapshot, systems, contact_curvature):
    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.newton import cholesky_resident
    from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction

    model, _ = snapshot
    matrices, gradients, score = systems
    assert not np.array_equal(matrices[0], matrices[1])
    assert not np.array_equal(gradients[0], gradients[1])
    image = machine.image(target='trn2')
    assert _device._DEVICE.is_char_device()
    public = set(segments.all_public_names())
    assert 'solve_newton' in public
    assert public.isdisjoint(('_chol', '_newton_direction', 'cholesky_resident', 'island_factor', 'island_solve'))
    builds, cases, results = {}, {}, {}
    compile_neff = _device._compile_neff

    def observe(kernel, folder):
        started = perf_counter()
        result = compile_neff(kernel, folder)
        key = f'{kernel.segment}/{state.nenv}'
        assert key not in builds
        stats = resources(Path(folder))
        assert stats['sbuf_bytes_per_partition'] == kernel.sbuf_allocated
        builds[key] = dict(stats, compile_seconds=perf_counter() - started, G=kernel.G,
                           live_peak=kernel.live_peak, estimate=kernel.sbuf_estimate,
                           emitted=kernel.instructions, allocated=kernel.sbuf_allocated)
        return result

    paths = dict(dense=[_chol.build(model)], direction=[_newton_direction.build(model)],
                 prefix=[stage.target for stage in cholesky_resident.build(model).steps])
    with patch.object(_device, '_compile_neff', observe):
        _, intact, removed, _ = contact_curvature[-1]
        assert not np.array_equal(intact, removed)
        for label, count, matrix in [('contact', 1, intact), ('removed', 7, removed)]:
            symmetric = (np.tril(matrix) + np.tril(matrix, -1).T).astype(np.float32)
            inputs = tuple(value[:count] for value in _inputs(symmetric, gradients[0], False, 0))
            state = _state(paths['dense'], model.nv, count)
            actual, cases[label] = _measure(model, paths['dense'], inputs, state, False)
            results['dense', label] = inputs, actual
        for path, kernels in paths.items():
            state = _state(kernels, model.nv)
            rounds = [('first', 0, 0, 100), ('second', 1, 1, 100)]
            if path == 'prefix':
                rounds.extend([('repad', 1, 1, 900), ('stale', 0, 1, 100)])
            for label, matrix, grad, pad in rounds:
                inputs = _inputs(matrices[matrix], gradients[grad], path == 'prefix', pad)
                actual, measurement = _measure(model, kernels, inputs, state, label == 'second')
                results[path, label] = inputs, actual
                cases[f'{path}/{label}'] = measurement
    expected = {f'{kernel.segment}/{COUNT}' for kernels in paths.values() for kernel in kernels}
    assert set(builds) == expected | {'_chol/1', '_chol/7'}
    report = dict(utc=datetime.now(UTC).isoformat(), target=image['target'], core=_device._CORE,
                  scope='Cholesky and direction leaves only; not solve_newton', runtime='nrtpy blocking execute',
                  versions={key: image['versions'][key] for key in ('nki', 'neuronx-cc', 'nrtpy', 'numpy', 'mujoco')},
                  model='humanoid', nv=model.nv, nenv=COUNT, builds=builds, cases=cases)
    yield results, score, cases
    destination = os.getenv('CHOLESKY_RESIDENT_REPORT')
    if destination and len(cases.get('rejected', {})) == 4:
        Path(destination).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def _factor(matrix, lower):
    np.testing.assert_array_equal(np.triu(lower, 1), 0)
    assert np.all(lower.diagonal(axis1=1, axis2=2) > 0)
    factor = lower.astype(np.float64)
    identity = np.broadcast_to(np.eye(matrix.shape[-1]), matrix.shape)
    return float(check_residual(matrix, identity, factor @ factor.swapaxes(1, 2), 'kernel'))


def _direction(actual):
    name, = {'solution', 'direction', 'search'}.intersection(actual)
    return actual[name]


def _equation(matrix, direction, grad):
    return float(check_residual(matrix, direction[..., None], -grad[..., None], 'kernel'))


@pytest.mark.parametrize('label', ['contact', 'removed'])
def test_contact_curvature(record, label):
    results, _, cases = record
    (matrix, grad, _, _), actual = results['dense', label]
    np.testing.assert_array_equal(actual['failed'], 0)
    np.testing.assert_array_equal(actual['matrix'].reshape(matrix.shape), matrix)
    np.testing.assert_array_equal(actual['rhs'], -grad)
    cases[label]['factor'] = _factor(matrix, actual['lower'].reshape(matrix.shape))
    cases[label]['solve'] = linear_checks(matrix, -grad[..., None], actual['solution'][..., None])


@pytest.mark.parametrize('path,label', [(path, label) for path in PATHS for label in ('first', 'second')]
                         + [('prefix', 'repad')])
def test_device_system(record, path, label):
    results, _, cases = record
    (coeff, grad, widths, _), actual = results[path, label]
    direction = _direction(actual)
    assert all(np.isfinite(array).all() for array in actual.values())
    np.testing.assert_array_equal(actual['h' if path == 'direction' else 'matrix'], coeff.reshape(COUNT, -1))
    np.testing.assert_array_equal(-actual['rhs'] if path == 'dense' else actual['grad'], grad)
    if path == 'prefix':
        np.testing.assert_array_equal(actual['ndof'][:, 0], widths)
        np.testing.assert_array_equal(actual['Mgrad'], -direction)
    stats = {}
    for width in np.unique(widths):
        mask = widths == width
        matrix = coeff[mask, :width, :width]
        force = grad[mask, :width]
        search = direction[mask, :width]
        np.testing.assert_array_equal(direction[mask, width:], 0)
        if path != 'direction':
            lower = actual['lower'].reshape(coeff.shape)[mask]
            np.testing.assert_array_equal(lower[:, width:], 0)
            np.testing.assert_array_equal(lower[:, :, width:], 0)
            np.testing.assert_array_equal(actual['failed' if path == 'dense' else 'not_spd'][mask], 0)
            if path == 'prefix':
                np.testing.assert_array_equal(actual['inverse'][mask, width:], 0)
        if not width:
            continue
        row = dict(rows=int(mask.sum()), tolerance=_residual_tolerance(int(width), RESIDUAL_ENTRY['kernel']),
                   direction=_equation(matrix, search, force))
        if width < grad.shape[1]:
            row['linear'] = linear_checks(matrix, -force[..., None], search[..., None])
        if path != 'direction':
            factor = lower[:, :width, :width]
            row['factor'] = _factor(matrix, factor)
            reference, failed = numpy_ref.factor(matrix)
            assert not failed.any()
            row['reference_factor'] = _factor(matrix, reference)
            row['reference_solve'] = _equation(matrix, numpy_ref.solve(reference, -force), force)
            row['max_abs_vs_reference_L'] = float(np.max(np.abs(factor - reference)))
            row['from_device_L'] = _equation(matrix, numpy_ref.solve(factor, -force), force)
            if path == 'prefix':
                product = factor.diagonal(axis1=1, axis2=2) * actual['inverse'][mask, :width]
                assert np.max(np.abs(product - 1)) <= 16 * np.finfo(np.float32).eps
        stats[str(width)] = row
    cases[f'{path}/{label}']['residuals'] = stats
    full = widths == grad.shape[1]
    baseline = results['dense', 'second' if label == 'repad' else label][1]
    np.testing.assert_array_equal(direction[full], baseline['solution'][full])
    if path == 'prefix':
        np.testing.assert_array_equal(actual['lower'][full], baseline['lower'][full])
    if label == 'repad':
        for name in set(actual) - {'matrix', 'grad', 'h', 'rhs'}:
            np.testing.assert_array_equal(actual[name], results[path, 'second'][1][name])


@pytest.mark.parametrize('path', PATHS)
@pytest.mark.parametrize('label', ['first', 'second'])
def test_newton(record, path, label):
    results, score, cases = record
    (matrix, grad, widths, orders), actual = results[path, label]
    full = widths == grad.shape[1]
    search = _direction(actual)
    gradient = -actual['rhs'] if path == 'dense' else actual['grad']
    checked = {}
    for order in np.unique(orders[full], axis=0):
        rows = np.flatnonzero(full & (orders == order).all(axis=1))
        inverse = np.argsort(order)
        np.testing.assert_array_equal(matrix[rows][:, inverse][:, :, inverse],
                                      np.broadcast_to(matrix[0], (len(rows), *matrix.shape[1:])))
        values = []
        for array in (search, gradient):
            assert np.all(array[rows] == array[rows[0]])
            values.append(array[rows[0], inverse])
        np.testing.assert_array_equal(values[1], grad[0])
        original = _equation(matrix[:1], values[0][None], grad[:1])
        if 'lower' in actual:
            lower = actual['lower'][rows[0]].reshape(matrix.shape[1:]).astype(np.float64)
            restored = (lower @ lower.T)[inverse][:, inverse]
            _equation(restored[None], values[0][None], grad[:1])
        verdicts = score(int(label == 'second'), values[0], grad=values[1])
        assert {item.field for item in verdicts} == {'newton:search', 'newton:grad'}
        assert all(item.ok for item in verdicts), [item.line() for item in verdicts]
        checked[str(rows[0])] = dict(order=order.tolist(), count=len(rows), original_backward=original,
                                     fields={item.field: [float(item.err), float(item.tol)] for item in verdicts})
    assert len(checked) > 1
    cases[f'{path}/{label}']['newton'] = checked


@pytest.mark.parametrize('fault', ['reverse', 'stale', 'offset', 'tail'])
def test_reject(record, fault):
    results, score, cases = record
    (matrix, grad, widths, orders), actual = results['prefix', 'second']
    search = actual['search'].copy()
    if fault == 'reverse':
        assert not np.array_equal(orders[1], np.argsort(orders[1]))
        wrong = search[1, orders[1]]
        verdict, = score(1, wrong)
        assert not verdict.ok and np.isfinite(verdict.err)
    elif fault == 'stale':
        stale = results['prefix', 'stale'][1]
        np.testing.assert_array_equal(stale['grad'], actual['grad'])
        verdict, = score(1, stale['search'][0])
        assert not verdict.ok and np.isfinite(verdict.err)
        with pytest.raises(AssertionError):
            _factor(matrix[:1], stale['lower'][:1].reshape(matrix[:1].shape))
    else:
        index = 2 if fault == 'offset' else COUNT - 1
        width = widths[index]
        search[index] = np.roll(search[index], 1) if fault == 'offset' else search[0]
        row = slice(index, index + 1)
        block, wrong, force = matrix[row, :width, :width], search[row, :width], grad[row, :width]
        with pytest.raises(AssertionError):
            _equation(block, wrong, force)
        error = metrics.backward_error(block, wrong, -force).max() / RESIDUAL_ENTRY['floor']
        detail = dict(field='backward', error=float(error),
                      limit=_residual_tolerance(int(width), RESIDUAL_ENTRY['kernel']))
    if fault in ('reverse', 'stale'):
        detail = dict(field=verdict.field, error=float(verdict.err), limit=float(verdict.tol))
    assert detail['error'] > detail['limit']
    cases.setdefault('rejected', {})[fault] = detail
