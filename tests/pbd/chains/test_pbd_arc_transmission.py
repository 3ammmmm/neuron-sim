"""Independent arc differences, scalar XPBD replay and support balance, then the same changing particle fields
run through both NKI execution levels.
"""

import math
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.chains.pbd_arc_transmission.reference import _geometry, _topology, pbd_arc_transmission
from neuron_sim.pbd.chains.pbd_arc_transmission.reference import pbd_arc_transmission as reference
from tests.support import compiled


def _arc(points, path):
    return math.fsum(math.dist(points[first], points[last]) for first, last in pairwise(path))


@pytest.mark.parametrize('factors', [[1., -1., .5], [-2., .25, 0.], [0., 0., 1.]])
@pytest.mark.parametrize('reverse', [False, True])
def test_gradient(factors, reverse):
    points = np.random.default_rng(42).normal(size=(6, 3))
    paths = [np.array([0, 2, 3, 2, 5]), np.array([2, 1]), np.array([4, 3, 2, 0])]
    if reverse:
        paths[0] = paths[0][::-1]

    def lengths(coords):
        return np.array([_arc(coords, path) for path in paths])

    arcs, gradient = _geometry(points[None], *_topology(paths, float), np.array([factors]))
    np.testing.assert_allclose(arcs[0], lengths(points), rtol=2e-15, atol=0)
    step = np.cbrt(np.finfo(float).eps)
    for index in np.ndindex(points.shape):
        perturb = np.zeros_like(points)
        perturb[index] = step
        difference = lengths(points + perturb) - lengths(points - perturb)
        expected = np.dot(factors, difference) / (2 * step)
        np.testing.assert_allclose(gradient[0][index], expected, atol=1e-9, rtol=0)


def _replay(timestep, position, velocity, acceleration, inv_mass, ratio, target, compliance,
            paths, valid, section_valid, constraint_valid, iterations):
    moving = valid & (inv_mass > 0)
    predicted = np.where(valid[..., None], position, 0).astype(float)
    predicted[moving] += timestep * (velocity[moving].astype(float) + timestep * acceleration[moving].astype(float))
    final = predicted.copy()
    multiplier = np.zeros(target.shape)
    reaction = np.zeros_like(final)
    arcs = np.zeros(ratio.shape)
    for env, points in enumerate(final):
        rows = []
        for row in range(target.shape[1]):
            sections = [(section, path[row]) for section, path in enumerate(paths)
                        if constraint_valid[env, row] and section_valid[env, row, section]
                        and all(valid[env, node] for node in path[row])]
            rows.append(sections)
        for _ in range(iterations):
            for row, sections in enumerate(rows):
                gradient = np.zeros_like(points)
                error = -float(target[env, row])
                for section, path in sections:
                    factor = float(ratio[env, row, section])
                    error += factor * _arc(points, path)
                    for start, end in pairwise(path):
                        distance = math.dist(points[start], points[end])
                        if distance:
                            vector = (points[end] - points[start]) * (factor / distance)
                            gradient[start] -= vector
                            gradient[end] += vector
                response = sum(float(inv_mass[env, node]) * np.dot(vector, vector)
                               for node, vector in enumerate(gradient) if moving[env, node])
                if not response:
                    continue
                alpha = float(compliance[env, row]) / timestep**2
                change = (-error - alpha * multiplier[env, row]) / (response + alpha)
                multiplier[env, row] += change
                for node, vector in enumerate(gradient):
                    if moving[env, node]:
                        points[node] += float(inv_mass[env, node]) * change * vector
                    elif valid[env, node]:
                        reaction[env, node] -= vector * change / timestep**2
        for row, sections in enumerate(rows):
            for section, path in sections:
                arcs[env, row, section] = _arc(points, path)
    recovered = np.zeros_like(final)
    recovered[moving] = (final[moving] - position[moving]) / timestep
    return predicted, final, recovered, multiplier, reaction, arcs


@pytest.mark.parametrize('dtype, size', [(np.float64, 1), (np.float64, 7), (np.float32, 129)])
@pytest.mark.parametrize('iterations', [0, 1, 5])
def test_replay(dtype, size, iterations):
    rng = np.random.default_rng(420)
    paths = (np.array([[0, 1], [5, 3]]), np.array([[1, 2, 1], [2, 1, 0]]),
             np.array([[2, 3, 3, 4], [4, 3, 1, 5]]))
    position = rng.uniform(-.5, .5, (size, 6, 3)).astype(dtype)
    position[:, 0, 0] = -0.
    velocity, acceleration = rng.uniform(-.1, .1, (2, *position.shape)).astype(dtype)
    weights = rng.uniform(.5, 2, position.shape[:2]).astype(dtype)
    weights[:, [0, 4]] = 0
    valid = np.ones(weights.shape, bool)
    valid[2::5, 5] = False
    weights[~valid] = np.nan
    enabled = np.ones((size, 2, 3), bool)
    enabled[1::3, 0, 1] = False
    enabled[3::7, 1] = False
    active = np.ones((size, 2), bool)
    active[4::6, 0] = False
    ratio = np.broadcast_to([[1., -.5, .25], [-1., .75, .5]], enabled.shape).astype(dtype)
    ratio[~enabled] = np.nan
    target = rng.uniform(-.25, .5, active.shape).astype(dtype)
    compliance = rng.uniform(.25, .75, active.shape).astype(dtype)
    args = (.5, position, velocity, acceleration, weights, ratio, target, compliance,
            paths, valid, enabled, active, iterations)
    expected = _replay(*args)
    result = pbd_arc_transmission(*args)
    for _name, actual, ref in zip(result._fields, result, expected, strict=True):
        assert actual.dtype == dtype and actual.shape == ref.shape
        if dtype == np.float32:
            bound = 16 * np.finfo(np.float32).eps * (np.abs(ref) + 1)
            peak = np.max(np.abs(actual - ref) / bound)
            assert peak <= 1
        else:
            np.testing.assert_allclose(actual, ref, atol=2e-14, rtol=2e-14)
    fixed = valid & (weights == 0)
    for points in (result.predicted_position, result.position):
        assert points[fixed].tobytes() == position[fixed].tobytes()
        assert not points[~valid].any()
    assert not result.velocity[fixed | ~valid].any()
    assert not result.reaction[~fixed].any()
    assert not result.multiplier[~active | ~enabled.any(axis=-1)].any()
    assert not result.arc_length[~enabled | ~active[..., None]].any()


def _line(dtype):
    position = np.zeros((1, 3, 3), dtype)
    position[0, :, 0] = [0, 2, 3]
    return dict(timestep=.25, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.array([[0, 1, 0]], dtype), ratio=np.array([[[1, -1]]], dtype),
                target=np.zeros((1, 1), dtype), compliance=np.zeros((1, 1), dtype),
                paths=(np.array([[0, 1]]), np.array([[1, 2]])), valid=np.ones((1, 3), bool),
                section_valid=np.ones((1, 1, 2), bool), constraint_valid=np.ones((1, 1), bool), iterations=1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shared_and_dynamic_target(dtype):
    data = _line(dtype)
    first = pbd_arc_transmission(**data)
    np.testing.assert_array_equal(first.position[0, :, 0], [0, 1.5, 3])
    np.testing.assert_array_equal(first.velocity[0, :, 0], [0, -2, 0])
    np.testing.assert_array_equal(first.multiplier, [[-.25]])
    np.testing.assert_array_equal(first.reaction[0, :, 0], [-4, 0, -4])
    data.update(position=first.position, velocity=first.velocity)
    data['target'][:] = 1
    second = pbd_arc_transmission(**data)
    np.testing.assert_array_equal(second.predicted_position[0, :, 0], [0, 1, 3])
    np.testing.assert_array_equal(second.position[0, :, 0], [0, 2, 3])
    np.testing.assert_array_equal(second.multiplier, [[.5]])
    np.testing.assert_array_equal(second.reaction[0, :, 0], [8, 0, 8])


@pytest.mark.parametrize('case', ['cancel', 'reverse', 'fixed', 'zero', 'disabled', 'empty'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_no_response(dtype, case):
    data = _line(dtype)
    data['target'][:] = 2
    data['compliance'][:] = .5
    if case == 'cancel':
        data['ratio'][:] = 1
    elif case == 'reverse':
        data['paths'] = (np.array([[0, 1, 0]]), np.array([[1, 0, 1]]))
    elif case == 'fixed':
        data['inv_mass'][:] = 0
    elif case == 'zero':
        data['position'][:] = 1
    elif case == 'disabled':
        data['section_valid'][:] = False
        data['target'][:] = np.nan
    else:
        data['paths'] = tuple(path[:0] for path in data['paths'])
        for key in ('target', 'compliance', 'ratio', 'section_valid', 'constraint_valid'):
            data[key] = data[key][:, :0]
    result = pbd_arc_transmission(**data)
    assert result.position.tobytes() == data['position'].tobytes()
    assert not result.velocity.any() and not result.reaction.any() and not result.multiplier.any()


def test_coincident_segment_and_disabled_section():
    data = _line(float)
    data['paths'] = (np.array([[0, 2, 1]]), np.array([[2, 1]]))
    data['position'][0, 2] = 0
    data['section_valid'][0, 0, 1] = False
    data['target'][:] = 1
    result = pbd_arc_transmission(**data)
    np.testing.assert_array_equal(result.arc_length, [[[1, 0]]])
    np.testing.assert_array_equal(result.reaction[0, :, 0], [0, 0, -16])


@pytest.mark.parametrize('key, bad', [('timestep', 0), ('iterations', True), ('iterations', -1),
                                     ('paths', (np.array([[0, 3]]),)), ('compliance', np.array([[-1.]])),
                                     ('target', np.array([[np.inf]])), ('ratio', np.ones((1, 1, 1)))])
def test_invalid(key, bad):
    data = _line(float)
    data[key] = bad
    with pytest.raises(ValueError):
        pbd_arc_transmission(**data)


def _scene(case, size):
    rng = np.random.default_rng(142)
    paths = (np.array([[0, 1, 2], [1, 3, 4]]), np.array([[2, 3], [2, 1]]))
    position = rng.uniform(-.5, .5, (size, 5, 3)).astype(np.float32)
    position[:, 0, 1] = -0.
    velocity, acceleration = rng.uniform(-.1, .1, (2, *position.shape)).astype(np.float32)
    inv_mass = rng.uniform(.5, 2., position.shape[:2]).astype(np.float32)
    inv_mass[:, [0, 4]] = 0
    valid = np.ones(inv_mass.shape, bool)
    ratio = np.broadcast_to([[1., -.5], [-.75, 1.25]], (size, 2, 2)).astype(np.float32)
    target = rng.uniform(-.25, .5, (size, 2)).astype(np.float32)
    compliance = rng.uniform(.25, .75, target.shape).astype(np.float32)
    section_valid = np.ones_like(ratio, bool)
    constraint_valid = np.ones_like(target, bool)
    iterations = 2
    if case == 'reverse':
        paths = (np.array([[0, 1, 2, 1], [1, 3, 3, 4]]), np.array([[2, 1], [4, 3]]))
        ratio[::2, 0] = [1., -2.]
        compliance[:, 1] = 0
    elif case == 'gated':
        valid[1::5, 4] = False
        position[~valid] = np.nan
        inv_mass[~valid] = np.nan
        section_valid[::3, 0, 1] = False
        section_valid[2::7, 1] = False
        constraint_valid[3::6, 0] = False
        ratio[~section_valid] = np.nan
        target[~constraint_valid] = np.nan
        compliance[~constraint_valid] = np.nan
        target[-1, 0] = -.75
    elif case == 'coincident':
        velocity.fill(0)
        acceleration.fill(0)
        position[:, 2] = position[:, 1]
        position[0] = .25
    elif case == 'fixed':
        inv_mass.fill(0)
    elif case == 'cancel':
        paths = (paths[0], paths[0][:, ::-1])
        ratio[:] = [1., -1.]
    elif case == 'empty':
        paths = tuple(path[:0] for path in paths)
        ratio, section_valid = ratio[:, :0], section_valid[:, :0]
        target, compliance, constraint_valid = target[:, :0], compliance[:, :0], constraint_valid[:, :0]
    elif case == 'predict':
        iterations = 0
    return dict(timestep=np.float32(.5), position=position, velocity=velocity, acceleration=acceleration,
                inv_mass=inv_mass, ratio=ratio, target=target, compliance=compliance, paths=paths, valid=valid,
                section_valid=section_valid, constraint_valid=constraint_valid, iterations=iterations)


def _compiled(kernel, data, folder):
    from neuron_sim.pbd.chains.pbd_arc_transmission import kernel as arc
    compile_trn2 = compiled.namespace()['compile_trn2']
    size, nodes = data['inv_mass'].shape
    rows, sections = data['ratio'].shape[1:]
    inputs = SimpleNamespace(nenv=size, **data)
    inputs.timestep = np.broadcast_to(data['timestep'], (size, 3))
    vector = (nodes, 3)
    tails = (vector, vector, vector, (rows, 1), vector, (rows * sections, 1)) if rows else (vector,) * 4
    batches = []
    for index, args in enumerate(kernel.batches(inputs)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for tile, tail in zip(outputs, tails, strict=True):
            assert tile.dtype == np.float32 and tile.shape == (128, 1, *tail)
        batches.append(outputs)
    assert len(batches) == (size + 127) // 128
    fields = [np.concatenate(parts)[:size, 0] for parts in zip(*batches, strict=True)]
    if not rows:
        fields.insert(3, np.empty_like(data['target']))
        fields.append(np.empty_like(data['ratio']))
        return arc.ArcTransmissionStep(*fields)
    fields[3] = fields[3][..., 0]
    fields[5] = fields[5].reshape(size, rows, sections)
    return arc.ArcTransmissionStep(*fields)


def _check(actual, expected, data):
    for name, result, truth in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == truth.shape and result.dtype == truth.dtype == np.float32
        if not result.size:
            continue
        assert np.isfinite(result).all() and np.isfinite(truth).all()
        truth = truth.astype(np.float64)
        error = np.abs(result - truth)
        fraction = error / (16 * np.finfo(np.float32).eps * (np.abs(truth) + 1))
        worst = np.unravel_index(fraction.argmax(), fraction.shape)
        assert fraction.max() <= 1, (name, worst, result[worst], truth[worst])
    valid = data['valid']
    fixed = valid & (data['inv_mass'] == 0)
    for points in (actual.predicted_position, actual.position):
        assert points[fixed].tobytes() == data['position'][fixed].tobytes()
        assert not points[~valid].any()
    assert not actual.velocity[fixed | ~valid].any()
    assert not actual.reaction[~fixed].any()
    enabled = data['section_valid'] & data['constraint_valid'][..., None]
    for section, path in enumerate(data['paths']):
        enabled[..., section] &= valid[:, path].all(axis=-1)
    assert not actual.arc_length[~enabled].any()
    assert not actual.multiplier[~enabled.any(axis=-1)].any()


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,size', [('shared', 7), ('reverse', 5), ('gated', 129),
                                       ('coincident', 3), ('fixed', 1), ('predict', 9), ('cancel', 4), ('empty', 2)])
def test_arc(level, case, size, tmp_path, monkeypatch):
    from neuron_sim.pbd.chains.pbd_arc_transmission import kernel as arc
    data = _scene(case, size)
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    kernel = arc.build(data['paths'], data['position'].shape[1], data['iterations'])
    expected_inputs = data.copy()
    for frame in range(2 if case == 'shared' else 1):
        expected = reference(**expected_inputs)
        if level == 'nki':
            actual = arc.pbd_arc_transmission(**data)
        else:
            actual = _compiled(kernel, data, tmp_path / str(frame))
        _check(actual, expected, data)
        if case in ('fixed', 'predict', 'coincident', 'cancel', 'empty'):
            count = 1 if case == 'coincident' else size
            assert actual.position[:count].tobytes() == actual.predicted_position[:count].tobytes()
            assert not actual.multiplier[:count].any() and not actual.reaction[:count].any()
        if case == 'shared' and frame == 0:
            assert actual.multiplier.any() and actual.reaction.any()
            new_target = data['target'] + np.float32(.375)
            new_mask = data['section_valid'].copy()
            new_mask[::2, 1, 0] = False
            for inputs, step in ((data, actual), (expected_inputs, expected)):
                inputs.update(position=step.position, velocity=step.velocity, target=new_target, section_valid=new_mask)
