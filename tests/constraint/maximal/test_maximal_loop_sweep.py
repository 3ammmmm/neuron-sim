"""Shared float32 checks for the two maximal-coordinate sweep backends.

The lowered trn2 program is executed for every physical batch and frame, and the reference is compared
with a global dense Schur replay and exact checks of shared-body updates.
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_loop_sweep.reference import maximal_loop_sweep
from tests.constraint.core.test_efc_jac import compile_program
from tests.support.chip_probe import resources
from tests.support.fixtures import assert_fields

CASES = [('triangle', 1, 1, 1), ('triangle', 7, 2, 1), ('triangle', 129, 4, 2),
         ('square', 7, 0, 1), ('square', 129, 3, 1), ('chain', 7, 1, 1), ('chain', 129, 2, 2),
         ('parallel', 7, 2, 1), ('fixed', 7, 3, 1), ('disabled', 7, 2, 1), ('zero', 7, 2, 1),
         ('mixed', 129, 2, 1), ('bad', 7, 1, 1), ('empty', 7, 2, 1), ('hand', 1, 1, 1),
         ('frames', 129, 2, 2)]


def _inputs(scene, count):
    topology = {'hand': 'triangle', 'zero': 'chain', 'mixed': 'square', 'bad': 'chain',
                'empty': 'chain', 'frames': 'triangle'}.get(scene, scene)
    data = _case(np.float32, topology, count)
    if scene == 'empty':
        data['body_id'] = data['body_id'][:0]
        for name in ('jacobian', 'active', 'bias', 'compliance'):
            data[name] = data[name][:, :0]
    if scene == 'hand':
        data['inv_mass'].fill(1)
        for name in ('velocity', 'jacobian', 'bias', 'compliance'):
            data[name].fill(0)
        data['velocity'][0, 0, 0] = 4
        data['jacobian'][..., 0] = [1, -1]
    if scene == 'zero':
        for name in ('inv_mass', 'inv_inertia', 'compliance'):
            data[name].fill(0)
        data['compliance'][:, 1] = .5
    if scene == 'mixed':
        data['active'][::2, 1] = False
        data['active'][3] = False
        data['inv_mass'][1::3, 2] = 0
        data['inv_inertia'][1::3, 2] = 0
        data['jacobian'][5, 0] = 0
        data['compliance'][5, 0] = 0
    if scene == 'bad':
        data['bias'][1, 0] = np.nan
        data['bias'][4, -1] = np.inf
    for name, poison in zip(('bias', 'jacobian', 'compliance'), (np.inf, np.nan, -np.inf), strict=True):
        data[name][~data['active']] = poison
    return data


def _compare(name, actual, target, exact):
    assert actual.shape == target.shape and actual.dtype == target.dtype == np.float32
    finite = np.isfinite(target)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_array_equal(actual[~finite], target[~finite], strict=True)
    np.testing.assert_array_equal(actual[exact], target[exact], strict=True)
    if not target.size:
        return
    ratio = np.zeros_like(target, dtype=np.float64)
    reference = target[finite].astype(np.float64)
    ratio[finite] = np.abs(actual[finite].astype(np.float64) - reference) / (1 + np.abs(reference))
    location = np.unravel_index(ratio.argmax(), ratio.shape)
    bound = 16 * np.finfo(np.float32).eps
    summary = f'{name} ratio={ratio.max():.10g} fraction={ratio.max()/bound:.10g} env={location[0]} {location=}'
    assert ratio.max() <= bound, summary


def _check(kernel, data, iterations, launch):
    count, bodies = data['inv_mass'].shape
    rows = len(data['body_id'])
    batches = []
    for args in kernel.batches(SimpleNamespace(nenv=count, **data)):
        if rows:
            mask = args[-1].reshape(-1, rows)
            start = len(batches) * len(mask)
            valid = data['active'][start:start + len(mask)].astype(np.int32)
            np.testing.assert_array_equal(mask[:len(valid)], valid, strict=True)
        outputs = launch(kernel, args)
        if not rows:
            empty = np.empty((128, kernel.G, 0, 1), np.float32)
            outputs = empty, outputs, empty
        shapes = ((rows, 1), (bodies, 6), (rows, 1))
        for output, shape in zip(outputs, shapes, strict=True):
            assert output.shape == (128, kernel.G, *shape)
        batches.append(outputs)
    assert len(batches) == (count + 128 * kernel.G - 1) // (128 * kernel.G)
    expected = maximal_loop_sweep(**data, iterations=iterations)
    actual = tuple(np.concatenate(parts).reshape(len(batches) * 128 * kernel.G, *target.shape[1:])[:count]
                   for parts, target in zip(zip(*batches, strict=True), expected, strict=True))
    fixed = (data['inv_mass'] == 0) & ~(data['inv_inertia'] != 0).any(axis=(2, 3))
    zero = (data['compliance'] == 0) & (fixed[:, data['body_id']].all(axis=2)
                                      | (data['jacobian'] == 0).all(axis=(2, 3)))
    exact_rows = ~data['active'] | zero
    exact_bodies = fixed | (~data['active'].any(axis=1))[:, None] | (iterations == 0)
    for name, result, target, exact in zip(kernel.writes, actual, expected,
                                           (exact_rows | (iterations == 0), exact_bodies, exact_rows), strict=True):
        _compare(name, result, target, exact)
    for fields in (actual, expected):
        bad = np.logical_or.reduce([~np.isfinite(field).reshape(count, -1).all(axis=1) for field in fields])
        np.testing.assert_array_equal(bad, (~np.isfinite(data['bias']) & data['active']).any(axis=1))
    return actual


def exercise(scene, count, iterations, group, launch):
    from neuron_sim.constraint.maximal.maximal_loop_sweep.kernel import build
    from neuron_sim.runtime import conv as _conv

    data = _inputs(scene, count)
    pairs = data['body_id'].copy()
    kernel = build(pairs, data['velocity'].shape[1], iterations, G=group)
    pairs.fill(-1)
    assert kernel.reads == ('inv_mass', 'inv_inertia', 'velocity', 'jacobian', 'bias', 'compliance', 'active')
    assert kernel.writes == ('impulse', 'velocity', 'residual')
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    with np.errstate(invalid='ignore'):
        before = _check(kernel, data, iterations, launch)
    if scene == 'hand':
        np.testing.assert_array_equal(before[0], [[-2, -1, .5]])
        np.testing.assert_array_equal(before[1][..., 0], [[1.5, 1, 1.5]])
        np.testing.assert_array_equal(before[2], [[.5, -.5, 0]])
    if scene == 'frames':
        for name in ('inv_mass', 'inv_inertia', 'velocity', 'jacobian', 'bias', 'compliance'):
            data[name][-1] *= 1.5
        data['active'][-1, 0] = False
        after = _check(kernel, data, iterations, launch)
        for old, new in zip(before, after, strict=True):
            np.testing.assert_array_equal(old[:-1], new[:-1], strict=True)
            assert np.any(old[-1] != new[-1])


@pytest.mark.simulator
@pytest.mark.parametrize('scene,count,iterations,group', CASES)
def test_sweep(scene, count, iterations, group):
    from tests.support import kernel_contract_checks as _testing

    def launch(kernel, args):
        with _testing.simulator_only():
            return kernel.simulate_batch(*args)

    exercise(scene, count, iterations, group, launch)


@pytest.mark.simulator
@pytest.mark.parametrize('pairs', [[[1, 1]], [[-1, 0]], [[0, 3]], [[0., 1.]], [[0]]])
def test_invalid_endpoints(pairs):
    from neuron_sim.constraint.maximal.maximal_loop_sweep.kernel import build

    with pytest.raises(ValueError):
        build(pairs, 3, 1)


@pytest.mark.compiled
@pytest.mark.parametrize('scene,count,iterations,group', CASES)
def test_compiled(scene, count, iterations, group, monkeypatch, tmp_path):
    from nki.compiler import driver

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compile_neff = driver._compile_bir_to_neff

    def observe(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        compiled = compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)
        assert compiled.target == 'trn2'
        return compiled

    monkeypatch.setattr(driver, '_compile_bir_to_neff', observe)
    launches = 0

    def launch(kernel, args):
        nonlocal launches
        folder = tmp_path / str(launches)
        folder.mkdir()
        launches += 1
        outputs, seconds, counts = compile_program(kernel, args, folder)
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
        if scene != 'empty':
            assert counts['TENSOR_TENSOR'] > 0
        return outputs

    exercise(scene, count, iterations, group, launch)


def _case(dtype, topology, nenv):
    rng = np.random.default_rng(5007)
    bodies = 3 if topology == 'triangle' else 4
    pairs = [(body, (body + 1) % bodies) for body in range(bodies)]
    if topology == 'chain':
        pairs.pop()
    if topology == 'parallel':
        pairs.insert(1, (0, 1))
    shape = (nenv, bodies)
    rows = (nenv, len(pairs))
    mass = rng.uniform(0.3, 1.7, shape)
    frame = rng.normal(size=(*shape, 3, 3))
    inertia = np.eye(3) + frame @ frame.swapaxes(-1, -2) / 4
    active = np.ones(rows, bool)
    if topology == 'fixed':
        mass[:, 0] = 0
        inertia[:, 0] = 0
    if topology == 'disabled':
        active[:, 1] = False
    fields = dict(inv_mass=mass, inv_inertia=inertia, velocity=rng.normal(size=(*shape, 6)),
                  jacobian=rng.normal(size=(*rows, 2, 6)), bias=rng.normal(size=rows),
                  compliance=rng.uniform(0.1, 1, rows))
    return {key: value.astype(dtype) for key, value in fields.items()} | dict(body_id=np.array(pairs), active=active)


def _dense(inv_mass, inv_inertia, velocity, body_id, jacobian, bias, compliance, active, iterations):
    initial = velocity.flatten()
    inverse = np.zeros((initial.size, initial.size))
    for body, mass in enumerate(inv_mass):
        start = 6 * body
        inverse[start:start + 3, start:start + 3] = mass * np.eye(3)
        inverse[start + 3:start + 6, start + 3:start + 6] = inv_inertia[body]
    rows = np.flatnonzero(active)
    matrix = np.zeros((len(rows), initial.size))
    for index, row in enumerate(rows):
        for end, body in enumerate(body_id[row]):
            matrix[index, 6 * body:6 * body + 6] += jacobian[row, end]
    system = matrix @ inverse @ matrix.T + np.diag(compliance[rows])
    rhs = -bias[rows] - matrix @ initial
    impulse = np.zeros(len(rows))
    for _ in range(iterations):
        for index, diagonal in enumerate(system.diagonal()):
            if diagonal:
                impulse[index] += (rhs[index] - system[index] @ impulse) / diagonal
    updated = initial + inverse @ matrix.T @ impulse
    full = np.zeros_like(bias)
    residual = np.zeros_like(bias)
    full[rows] = impulse
    residual[rows] = system @ impulse - rhs
    return full, updated.reshape(velocity.shape), residual


def _reference_check(inputs, iterations):
    before = {key: value.copy() for key, value in inputs.items()}
    expected = []
    for env in range(len(inputs['velocity'])):
        sample = {key: value[env].astype(np.float64) for key, value in inputs.items() if value.dtype.kind == 'f'}
        expected.append(_dense(**sample, body_id=inputs['body_id'], active=inputs['active'][env],
                               iterations=iterations))
    result = maximal_loop_sweep(**inputs, iterations=iterations)
    for key, value in before.items():
        np.testing.assert_array_equal(inputs[key], value)
    for actual, reference in zip(result, zip(*expected, strict=True), strict=True):
        assert_fields({'solve_m_residual': actual}, {'solve_m_residual': np.stack(reference)},
                      'solve_m', dtype=inputs['velocity'].dtype)
    for output in (result[0], result[2]):
        np.testing.assert_array_equal(output[~inputs['active']], 0)
    return result


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('topology', ['triangle', 'square', 'chain', 'disabled', 'fixed', 'parallel'])
@pytest.mark.parametrize('nenv', [1, 7])
def test_dense_replay(dtype, topology, nenv):
    inputs = _case(dtype, topology, nenv)
    for iterations in range(5):
        impulse, velocity, _ = _reference_check(inputs, iterations)
        if not iterations:
            np.testing.assert_array_equal(impulse, 0)
            np.testing.assert_array_equal(velocity, inputs['velocity'])
        if topology == 'fixed':
            np.testing.assert_array_equal(velocity[:, 0], inputs['velocity'][:, 0])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_closing_edge_reads_current_velocity(dtype):
    inputs = _case(dtype, 'triangle', 1)
    inputs['inv_mass'].fill(1)
    for key in ('velocity', 'jacobian', 'bias', 'compliance'):
        inputs[key].fill(0)
    inputs['velocity'][0, 0, 0] = 4
    inputs['jacobian'][..., 0] = [1, -1]
    impulse, velocity, residual = maximal_loop_sweep(**inputs, iterations=1)
    np.testing.assert_array_equal(impulse, [[-2, -1, 0.5]])
    np.testing.assert_array_equal(velocity[..., 0], [[1.5, 1, 1.5]])
    np.testing.assert_array_equal(residual, [[0.5, -0.5, 0]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_tail_isolation(dtype):
    inputs = _case(dtype, 'square', 129)
    inputs['active'][::2, 1] = False
    inputs['active'][3] = False
    for key in ('bias', 'jacobian', 'compliance'):
        inputs[key][~inputs['active']] = np.nan
    baseline = _reference_check(inputs, 3)
    inputs['bias'][-1, -1] += 8
    changed = _reference_check(inputs, 3)
    for first, second in zip(baseline, changed, strict=True):
        np.testing.assert_array_equal(first[:-1], second[:-1])
        assert np.any(first[-1] != second[-1])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_fixed_pair_zero_response(dtype):
    inputs = _case(dtype, 'chain', 1)
    for key in ('inv_mass', 'inv_inertia', 'velocity', 'compliance'):
        inputs[key].fill(0)
    inputs['bias'][:] = [1, 2, -4]
    inputs['compliance'][0, 1] = 0.5
    impulse, velocity, residual = _reference_check(inputs, 2)
    np.testing.assert_array_equal(impulse, [[0, -4, 0]])
    np.testing.assert_array_equal(velocity, 0)
    np.testing.assert_array_equal(residual, [[1, 0, -4]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_empty_rows(dtype):
    inputs = _case(dtype, 'chain', 7)
    inputs['body_id'] = inputs['body_id'][:0]
    for key in ('jacobian', 'bias', 'compliance', 'active'):
        inputs[key] = inputs[key][:, :0]
    _reference_check(inputs, 2)
