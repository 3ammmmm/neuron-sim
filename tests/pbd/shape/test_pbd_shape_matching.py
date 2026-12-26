"""Independent proper polar fits and particle-by-particle projection replay, then exercise the same particle steps
through NKI and simulated trn2 executables.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_shape_matching.reference import _rotation, pbd_shape_matching
from tests.support import compiled
from tests.support import fixtures as testing
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_inputs(dtype, nenv=1):
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                      [1, 1, 0], [1, 0, 1], [1, 1, 1]], dtype)
    rest = np.tile(nodes, (nenv, 1, 1))
    return dict(timestep=0.5, position=rest.copy(), velocity=np.zeros_like(rest), acceleration=np.zeros_like(rest),
                mass=np.tile(np.array([1, 2, 3, 2, 1, 4, 2], dtype), (nenv, 1)), rest_position=rest,
                membership=np.array([[1, 1, 1, 1, 0, 0, 0], [0, 1, 0, 1, 1, 1, 1]], bool),
                fixed=np.zeros(rest.shape[:2], bool), valid=np.ones(rest.shape[:2], bool), iterations=1)


def _polar(matrix):
    left, singular, right = np.linalg.svd(matrix)
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    return left @ right, np.linalg.matrix_rank(np.diag(singular))


def _reference(timestep, position, velocity, acceleration, mass, rest_position, membership, fixed, valid, iterations):
    moving = valid & ~fixed
    predicted = np.where(valid[..., None], position, 0).astype(float)
    predicted[moving] += timestep * velocity[moving].astype(float) + timestep**2 * acceleration[moving].astype(float)
    current = predicted.copy()
    for env in range(len(current)):
        for _ in range(iterations):
            targets = [[] for _ in current[env]]
            for cluster in membership:
                nodes = np.flatnonzero(cluster & valid[env])
                if len(nodes) < 3:
                    continue
                weights = mass[env, nodes].astype(float)
                rest = rest_position[env, nodes].astype(float)
                now = current[env, nodes]
                center = np.average(now, axis=0, weights=weights)
                offsets = rest - np.average(rest, axis=0, weights=weights)
                moment = sum(weight * np.outer(point - center, offset)
                             for weight, point, offset in zip(weights, now, offsets, strict=True))
                rotation, rank = _polar(moment)
                if rank >= 2:
                    for node, offset in zip(nodes, offsets, strict=True):
                        targets[node].append(center + rotation @ offset)
            for node, goals in enumerate(targets):
                if goals and moving[env, node]:
                    current[env, node] = sum(goals) / len(goals)
    recovered = np.zeros_like(current)
    recovered[moving] = (current[moving] - position[moving]) / timestep
    return predicted, current, recovered


def _compare(actual, expected, field='qpos'):
    testing.assert_fields({field: actual}, {field: expected}, 'integrate_euler', dtype=actual.dtype)


def _reference_check(inputs):
    expected = _reference(**inputs)
    snapshots = {key: value.copy() for key, value in inputs.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = pbd_shape_matching(**inputs)
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(inputs[key], snapshot, strict=True)
    for actual, target, field in zip(result, expected, ('qpos', 'qpos', 'qvel'), strict=True):
        assert actual.dtype == inputs['position'].dtype
        _compare(actual, target, field)
    fixed = inputs['fixed'] & inputs['valid']
    for points in result[:2]:
        np.testing.assert_array_equal(points[fixed], inputs['position'][fixed])
        np.testing.assert_array_equal(points[~inputs['valid']], 0)
    np.testing.assert_array_equal(result.velocity[fixed | ~inputs['valid']], 0)
    assert not np.shares_memory(result.position, result.predicted_position)
    return result


@pytest.mark.parametrize('angle', [0, np.pi, 1.79, -0.42])
def test_rigid_motion(dtype, angle):
    inputs = _reference_inputs(dtype)
    axis = np.array([2, -3, 1]) / np.sqrt(14)
    skew = np.cross(axis, np.eye(3)).T
    rotation = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
    inputs['position'][:] = inputs['rest_position'] @ rotation.T
    inputs['velocity'][:] = [0.5, -0.25, 1]
    result = _reference_check(inputs)
    _compare(result.position, inputs['position'] + 0.5 * inputs['velocity'])
    _compare(result.velocity, inputs['velocity'], 'qvel')


def test_weighted_center_and_planar_fit(dtype):
    inputs = _reference_inputs(dtype)
    inputs['membership'] = np.array([[1, 1, 1, 0, 0, 0, 0]], bool)
    inputs['position'] *= 2
    result = _reference_check(inputs)
    _compare(result.position[0, :3], inputs['rest_position'][0, :3] + [1 / 3, 1 / 2, 0])
    np.testing.assert_array_equal(result.position[0, 3:], inputs['position'][0, 3:])


def test_reflection_flips_shortest_axis(dtype):
    inputs = _reference_inputs(dtype)
    inputs['membership'] = np.array([[1] * 6 + [0]], bool)
    inputs['mass'].fill(1)
    inputs['rest_position'][0, :6] = np.vstack((np.eye(3), -np.eye(3))) * [3, 2, 1]
    inputs['position'][:] = inputs['rest_position'] * [-1, 1, 1]
    result = _reference_check(inputs)
    np.testing.assert_array_equal(result.position[0, :6], inputs['rest_position'][0, :6] * [-1, 1, -1])


def test_fixed_sweep_error_vs_polar(dtype):
    moment = np.array([[2, -1, 3], [1, 3, 0], [-2, 1, 1]], dtype)
    optimum, _ = _polar(moment.astype(float))
    early = _rotation(moment, 1)
    late = _rotation(moment, 5)
    assert np.linalg.norm(late - optimum) < np.linalg.norm(early - optimum)
    assert np.sum(moment * early) < np.sum(moment * late)
    for rotation in (early, late):
        assert np.linalg.det(rotation) > 0
        _compare(rotation.T @ rotation, np.eye(3))
    _compare(late, optimum)


@pytest.mark.parametrize('nenv, rounds', [(1, 0), (1, 1), (7, 3), (129, 2)])
def test_shared_projection(dtype, nenv, rounds):
    inputs = _reference_inputs(dtype, nenv)
    rng = np.random.default_rng(1011)
    for field in ('velocity', 'acceleration'):
        inputs[field][:] = rng.uniform(-0.25, 0.25, inputs[field].shape)
    inputs['iterations'] = rounds
    inputs['fixed'][::2, 0] = True
    inputs['position'][-1, 3] += [0.25, 0.5, -0.125]
    inputs['mass'][-1, 1] = 5
    inputs['rest_position'][-1, 4, 2] = 0.125
    _reference_check(inputs)


def test_fixed_anchor_and_padding(dtype):
    inputs = _reference_inputs(dtype, 7)
    inputs['fixed'][:, 1] = True
    inputs['fixed'][-1] = True
    inputs['velocity'][:, 1] = 10
    inputs['position'][:, 1, 0] = 1.5
    inputs['valid'][::2, 6] = False
    for key in ('mass', 'rest_position', 'position', 'velocity', 'acceleration'):
        inputs[key][~inputs['valid']] = np.nan
    result = _reference_check(inputs)
    assert np.any(result.position[0, 0] != inputs['position'][0, 0])


def test_degenerate_cluster_does_not_dilute_shared_correction(dtype):
    inputs = _reference_inputs(dtype)
    inputs['membership'][1] = [False, True, False, True, False, False, False]
    inputs['position'][0, 1] = [2, 1, 0]
    _reference_check(inputs)


def test_sweep_count_reaches_projection(dtype):
    inputs = _reference_inputs(dtype)
    inputs['position'][0, 2] = [1, -0.5, 1.25]
    _, optimum, _ = _reference(**inputs)
    early = pbd_shape_matching(**inputs, rotation_sweeps=1)
    late = _reference_check(inputs)
    assert np.linalg.norm(late.position - optimum) < np.linalg.norm(early.position - optimum)


@pytest.mark.parametrize('case', ['empty', 'none', 'single', 'line', 'collapsed', 'rest_collapsed'])
def test_degenerate(dtype, case):
    inputs = _reference_inputs(dtype)
    inputs['velocity'][:] = [0.5, 0.25, -1]
    inputs['position'] *= 2
    if case == 'none':
        inputs['membership'] = inputs['membership'][:0]
    elif case in ('empty', 'single'):
        inputs['membership'][:] = False
        inputs['membership'][:, 0] = case == 'single'
    elif case == 'line':
        inputs['position'][0] = np.arange(7)[:, None] * [1, -2, 3]
    else:
        inputs['position' if case == 'collapsed' else 'rest_position'].fill(0)
    result = _reference_check(inputs)
    np.testing.assert_array_equal(result.position, result.predicted_position)


def test_continuous_steps(dtype):
    inputs = _reference_inputs(dtype, 7)
    inputs['iterations'] = 2
    inputs['fixed'][:, 0] = True
    inputs['acceleration'][:, 3, 1] = -0.125
    inputs['velocity'][:, 4, 2] = np.arange(7) / 32
    for _ in range(5):
        result = _reference_check(inputs)
        inputs.update(position=result.position, velocity=result.velocity)


@pytest.mark.parametrize('key, value', [('iterations', -1), ('rotation_sweeps', 0), ('iterations', True),
                                        ('timestep', np.inf), ('membership', np.ones((1, 7)))])
def test_invalid_arguments(key, value):
    inputs = _reference_inputs(np.float64)
    inputs[key] = value
    with pytest.raises(ValueError):
        pbd_shape_matching(**inputs)


CASES = ('rigid', 'half_turn', 'weighted', 'planar', 'shared', 'anchors', 'invalid', 'line', 'collapsed',
         'sparse', 'prediction', 'one_sweep', 'repeat', 'nonfinite', 'tail')


def _kernel_inputs(case):
    nenv = 129 if case == 'tail' else 1 if case in ('planar', 'half_turn', 'weighted') else 7
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                      [1, 1, 0], [1, 0, 1], [1, 1, 1]], np.float32)
    rest = np.tile(nodes, (nenv, 1, 1))
    membership = np.array([[1, 1, 1, 1, 0, 0, 0], [0, 1, 0, 1, 1, 1, 1]], bool)
    mass = np.tile(np.array([1, 2, 3, 2, 1, 4, 2], np.float32), (nenv, 1))
    valid = np.ones(mass.shape, bool)
    fixed = np.zeros_like(valid)
    rng = np.random.default_rng(137)
    position = rest + rng.uniform(-.25, .25, rest.shape).astype(np.float32)
    velocity = rng.uniform(-.2, .2, rest.shape).astype(np.float32)
    acceleration = rng.uniform(-.1, .1, rest.shape).astype(np.float32)
    if case in ('rigid', 'half_turn'):
        axis = np.array([2, -3, 1]) / np.sqrt(14)
        skew = np.cross(axis, np.eye(3)).T
        angles = np.linspace(-2.7, 2.7, nenv) if case == 'rigid' else [np.pi]
        for env, angle in enumerate(angles):
            rotation = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
            position[env] = rest[env] @ rotation.T + [.5, -.2, .3]
        velocity[:] = [.125, -.25, .375]
        acceleration.fill(0)
    elif case in ('weighted', 'planar'):
        membership = membership[:1]
        membership[0, 3] = case == 'weighted'
        position[:] = 2 * rest
        velocity.fill(0)
        acceleration.fill(0)
    elif case == 'anchors':
        fixed[:, [1, 6]] = True
        fixed[0] = True
        velocity[fixed] = np.nan
        acceleration[fixed] = np.inf
    elif case == 'invalid':
        valid[::2, [2, 3]] = False
        valid[1::2, 5] = False
        valid[-1] = False
        position[~valid] = np.nan
        rest[~valid] = -np.inf
        mass[~valid] = np.nan
    elif case == 'line':
        rest[..., 1:] = 0
    elif case == 'collapsed':
        position.fill(0)
        velocity.fill(0)
        acceleration.fill(0)
    elif case == 'sparse':
        membership[0] = False
        membership[1, 4:] = False
    elif case == 'nonfinite':
        velocity[1, 2, 1] = np.nan
        acceleration[4, 5, 0] = np.inf
        velocity[5, 0, 2] = -np.inf
    elif case == 'tail':
        fixed[::3, 1] = True
        valid[1::4, 3] = False
        valid[2::5, [4, 5, 6]] = False
        mass[::2, 1] = 5
        position[-1, 1] += [.4, -.3, .2]
    return dict(timestep=.375 if case == 'anchors' else .5, position=position, velocity=velocity,
                acceleration=acceleration, mass=mass, rest_position=rest, membership=membership,
                fixed=fixed, valid=valid, iterations={'prediction': 0, 'repeat': 2}.get(case, 1),
                rotation_sweeps=1 if case == 'one_sweep' else 5)


def _kernel_check(case, inputs, actual):
    with np.errstate(invalid='ignore'):
        expected = pbd_shape_matching(**inputs)
    fixed, valid = inputs['fixed'], inputs['valid']
    for name, result, reference in zip(expected._fields, actual, expected, strict=True):
        assert result.dtype == reference.dtype == np.float32 and result.shape == reference.shape
        for classify in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(classify(result), classify(reference))
        finite = np.isfinite(reference)
        np.testing.assert_array_equal((~np.isfinite(result)).any(axis=(1, 2)), (~finite).any(axis=(1, 2)))
        ratio = np.zeros_like(reference, dtype=np.float64)
        target = reference[finite].astype(np.float64)
        ratio[finite] = abs(result[finite] - target) / (abs(target) + 1)
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 16 * np.finfo(np.float32).eps, (case, name, index, result[index], reference[index])
        np.testing.assert_array_equal(result[~valid | fixed], reference[~valid | fixed])
        if name == 'predicted_position':
            np.testing.assert_array_equal(result, reference)
        if case in ('prediction', 'line', 'collapsed', 'sparse'):
            np.testing.assert_array_equal(result, reference)
        if case in ('weighted', 'planar'):
            members = inputs['membership'][0]
            np.testing.assert_array_equal(result[:, ~members], reference[:, ~members])
    if case in ('rigid', 'half_turn'):
        np.testing.assert_allclose(actual.position, actual.predicted_position,
                                   rtol=0, atol=16 * np.finfo(np.float32).eps)
    if case == 'shared':
        assert np.max(abs(actual.position[:, [1, 3]] - actual.predicted_position[:, [1, 3]])) > .01
    if case in ('weighted', 'planar'):
        members = inputs['membership'][0]
        rest = inputs['rest_position'][0, members]
        center = np.average(rest, axis=0, weights=inputs['mass'][0, members])
        np.testing.assert_allclose(actual.position[0, members], rest + center,
                                   rtol=0, atol=16 * np.finfo(np.float32).eps)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_level1(case):
    from neuron_sim.pbd.shape.pbd_shape_matching import kernel

    inputs = _kernel_inputs(case)
    _kernel_check(case, inputs, kernel.pbd_shape_matching(**inputs))


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_level2(case, monkeypatch, tmp_path):
    from nki import _config

    from neuron_sim.pbd.shape.pbd_shape_matching import kernel

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compile_trn2 = compiled.namespace()['compile_trn2']
    inputs = _kernel_inputs(case)
    data = SimpleNamespace(**inputs, nenv=len(inputs['position']))
    data.timestep = np.full((data.nenv, 3), inputs['timestep'], np.float32)
    leaf = kernel.build(data.membership, data.iterations, data.rotation_sweeps)
    batches = []
    for index, args in enumerate(leaf.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and 'bir_sim finished' in log
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= leaf.sbuf_peak <= 212984
        assert len(outputs) == 3
        for tile in outputs:
            assert tile.shape == (128, 1, *data.position.shape[1:]) and tile.dtype == np.float32
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    result = kernel.ShapeMatchingStep(*(np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True)))
    _kernel_check(case, inputs, result)
