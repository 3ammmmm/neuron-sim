"""Independent least-squares fits and direct per-node target sums, then compare resident cluster diagnostics and
committed nodes with the reference.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_overlap_clusters.reference import pbd_overlap_clusters
from neuron_sim.pbd.shape.pbd_shape_matching.reference import _rotation
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _case(dtype, environments=1, clusters=3):
    rest = np.tile(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                             [1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype), (environments, 1, 1))
    membership = np.array([[1, 1, 1, 1, 0, 0, 0], [0, 1, 1, 1, 1, 1, 0],
                           [1, 1, 0, 1, 1, 0, 1]], bool)[:clusters]
    shape = rest.shape[:2]
    return dict(timestep=0.5, position=rest.copy(), velocity=np.zeros_like(rest), acceleration=np.zeros_like(rest),
                rest_position=rest, mass=np.ones(shape, dtype), membership=membership,
                member_weight=np.ones(membership.shape, dtype), compliance=np.zeros(shape, dtype),
                fixed=np.zeros(shape, bool), valid=np.ones(shape, bool), iterations=1)


def _reference(timestep, position, velocity, acceleration, mass, rest_position, membership, member_weight,
               compliance, fixed, valid, iterations):
    moving = valid & ~fixed
    predicted = np.where(valid[..., None], position, 0).astype(float)
    predicted[moving] += timestep * (velocity[moving].astype(float) + timestep * acceleration[moving].astype(float))
    current = predicted.copy()
    multiplier = np.zeros_like(current)
    magnitude = np.zeros_like(current)
    blend = np.broadcast_to(member_weight, (len(current), *membership.shape))
    for env, points in enumerate(current):
        previous = [set() for _ in points]
        for _ in range(iterations):
            goals = [{} for _ in points]
            for cluster, mask in enumerate(membership):
                nodes = np.flatnonzero(mask & valid[env])
                if len(nodes) < 3:
                    continue
                masses = mass[env, nodes].astype(float)
                rest = rest_position[env, nodes].astype(float)
                offsets = rest - np.average(rest, axis=0, weights=masses)
                center = np.average(points[nodes], axis=0, weights=masses)
                matrix = offsets.T @ np.diag(masses) @ (points[nodes] - center)
                if np.linalg.matrix_rank(matrix) < 2:
                    continue
                left, _, right = np.linalg.svd(matrix)
                if np.linalg.det(left @ right) < 0:
                    left[:, -1] *= -1
                for node, goal in zip(nodes, offsets @ left @ right + center, strict=True):
                    if blend[env, cluster, node] > 0:
                        goals[node][cluster] = goal
            for node in np.flatnonzero(moving[env]):
                targets = goals[node]
                if previous[node] != targets.keys():
                    multiplier[env, node] = 0
                    previous[node] = set(targets)
                if not targets:
                    continue
                weights = [float(blend[env, cluster, node]) for cluster in targets]
                pairs = zip(weights, targets.values(), strict=True)
                target = sum(weight * goal for weight, goal in pairs) / sum(weights)
                inertia = float(mass[env, node])
                softness = float(compliance[env, node]) / timestep**2
                old = multiplier[env, node].copy()
                free = points[node] - old / inertia
                updated = (target - free) / (1 / inertia + softness)
                magnitude[env, node] += abs(updated - old)
                multiplier[env, node] = updated
                points[node] = free + updated / inertia
    recovered = np.zeros_like(current)
    recovered[moving] = (current[moving] - position[moving]) / timestep
    return (predicted, current, recovered, multiplier), magnitude


def _check(inputs):
    snapshots = {key: value.copy() for key, value in inputs.items() if isinstance(value, np.ndarray)}
    expected, magnitude = _reference(**inputs)
    with np.errstate(all='raise'):
        result = pbd_overlap_clusters(**inputs)
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(inputs[key], snapshot, strict=True)
    dtype = inputs['position'].dtype
    rounds = max(1, inputs['iterations'])
    for name, actual, reference in zip(result._fields, result, expected, strict=True):
        assert actual.shape == reference.shape and actual.dtype == dtype
        scale = 1 + abs(reference)
        if name == 'velocity':
            scale = rounds * (1 + (abs(expected[1]) + abs(inputs['position'].astype(float))) / inputs['timestep'])
            scale[~inputs['valid']] = 1
        if name == 'multiplier':
            scale = rounds * (1 + magnitude)
        ratio = np.max(abs(actual - reference) / (16 * np.finfo(dtype).eps * scale))
        assert ratio <= 1, (name, ratio)
    fixed = inputs['valid'] & inputs['fixed']
    for points in result[:2]:
        assert points[fixed].tobytes() == inputs['position'][fixed].tobytes()
        np.testing.assert_array_equal(points[~inputs['valid']], 0)
    for field in result[2:]:
        np.testing.assert_array_equal(field[fixed | ~inputs['valid']], 0)
    return result


@pytest.mark.parametrize('clusters', [2, 3])
@pytest.mark.parametrize('environments,rounds', [(1, 1), (7, 4), (129, 3)])
def test_weighted_overlap(dtype, clusters, environments, rounds):
    inputs = _case(dtype, environments, clusters)
    rng = np.random.default_rng(44)
    inputs['iterations'] = rounds
    inputs['position'][:, 1] += [0.25, -0.25, 0.375]
    for name in ('velocity', 'acceleration'):
        inputs[name][:] = rng.uniform(-0.25, 0.25, inputs[name].shape)
    inputs['mass'][:] = rng.uniform(0.5, 2, inputs['mass'].shape)
    inputs['compliance'][:] = rng.uniform(0.01, 0.3, inputs['mass'].shape)
    inputs['member_weight'] = rng.uniform(0.1, 3, (environments, clusters, 7)).astype(dtype)
    inputs['fixed'][1::3, 0] = True
    inputs['valid'][2::4, 6] = False
    for name in ('position', 'rest_position', 'mass', 'compliance'):
        inputs[name][~inputs['valid']] = np.nan
    _check(inputs)


def test_rigid_motion(dtype):
    inputs = _case(dtype)
    inputs['position'][:] = inputs['rest_position'][..., [2, 0, 1]] + [1, -1, 0.5]
    inputs['velocity'][:] = [0.5, -0.25, 1]
    result = _check(inputs)
    assert np.max(abs(result.position - result.predicted_position)) <= 16 * np.finfo(dtype).eps


def test_reflection(dtype):
    inputs = _case(dtype, clusters=1)
    inputs['rest_position'][0, 1, 0] = 2
    inputs['position'][:] = inputs['rest_position'] * [-1, 1, 1]
    result = _check(inputs)
    assert np.linalg.det(result.position[0, 1:4] - result.position[0, 0]) > 0


@pytest.mark.parametrize('mode', ['fixed', 'empty', 'zero_weight', 'collinear', 'few', 'zero_rounds'])
def test_no_response(dtype, mode):
    inputs = _case(dtype, clusters=0 if mode == 'empty' else 3)
    inputs['velocity'][:] = [0.25, -0.5, 1]
    inputs['position'][0, 1] += 1
    if mode == 'fixed':
        inputs['fixed'][:] = True
        inputs['position'][0, 0, 0] = -0.0
    elif mode == 'zero_weight':
        inputs['member_weight'][:] = 0
    elif mode == 'collinear':
        inputs['rest_position'][..., 1:] = 0
    elif mode == 'few':
        inputs['valid'][:, 2:] = False
    elif mode == 'zero_rounds':
        inputs['iterations'] = 0
    result = _check(inputs)
    np.testing.assert_array_equal(result.position, result.predicted_position)
    np.testing.assert_array_equal(result.multiplier, 0)
    np.testing.assert_array_equal(result.velocity, np.where(
        (inputs['valid'] & ~inputs['fixed'])[..., None], inputs['velocity'], 0))


@pytest.mark.parametrize('timestep', [0.25, 0.5])
def test_planar_stretch(dtype, timestep):
    inputs = _case(dtype, clusters=1)
    inputs['rest_position'][0, :4] = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0]]
    inputs['position'][:] = 2 * inputs['rest_position']
    inputs['mass'][:] = 2
    inputs['compliance'][:] = 0.125
    inputs['timestep'] = timestep
    inputs['iterations'] = 4
    result = _check(inputs)
    fraction = 1 / (1 + 2 * 0.125 / timestep**2)
    expected = (2 - fraction) * inputs['rest_position'][0, :4].astype(float)
    assert np.max(abs(result.position[0, :4] - expected)) <= 16 * np.finfo(dtype).eps


def test_zero_weight_still_fits(dtype):
    inputs = _case(dtype, clusters=2)
    inputs['position'][0, 1, 0] += 0.5
    inputs['member_weight'][:, 1] = 0
    inputs['member_weight'][1, 3] = 0
    result = _check(inputs)
    np.testing.assert_array_equal(result.position[:, 1], result.predicted_position[:, 1])
    assert np.any(result.position[:, 0] != result.predicted_position[:, 0])


@pytest.mark.parametrize('gain', [True, False])
def test_changing_contributors(dtype, gain):
    inputs = _case(dtype, clusters=2)
    inputs['membership'][:] = [[1, 1, 1, 0, 0, 0, 1], [0, 0, 1, 1, 1, 1, 0]]
    inputs['rest_position'][0] = [[-1, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0],
                                  [1, -1, 0], [1, 1, 0], [0, 0, 0]]
    inputs['position'][:] = inputs['rest_position']
    inputs['position'][0, 3:5, 1] = -5
    inputs['fixed'][:] = True
    inputs['fixed'][0, 2] = False
    if gain:
        inputs['position'][0, 2, 1] = 0
        inputs['compliance'][0, 2] = 0.125
    first = _check(inputs)
    assert (first.position[0, 2, 1] != 0) == gain
    inputs['iterations'] = 2
    second = _check(inputs)
    assert np.any(first.position != second.position)


EPS = np.finfo(np.float32).eps
CASES = ('rigid', 'overlap', 'weights', 'reverse', 'tail', 'rounds', 'fixed', 'degenerate', 'switch')
ROTATION = np.array([[1, -2, 2], [2, 2, 1], [-2, 1, 2]], np.float32) / 3


def _frame(case):
    count = 129 if case == 'tail' else 1 if case in ('rigid', 'rounds') else 7
    rest = np.tile(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1],
                             [2, 0, 0]], np.float32), (count, 1, 1))
    membership = np.array([[1, 1, 1, 1, 0, 0, 0], [0, 1, 1, 1, 1, 1, 0], [1, 1, 0, 0, 0, 0, 1]], bool)
    position = rest @ ROTATION.T + np.array([.25, -.5, .125], np.float32)
    velocity = np.zeros_like(position)
    acceleration = np.zeros_like(position)
    mass = np.tile(np.array([1, 1.25, .75, 1, 1.5, .5, 1], np.float32), (count, 1))
    fixed = np.zeros_like(mass, bool)
    valid = np.ones_like(fixed)
    weights = np.ones((count, *membership.shape), np.float32)
    env = np.arange(count)
    if case == 'switch':
        membership = np.array([[1, 1, 1, 0, 0, 0, 1], [0, 0, 1, 1, 1, 1, 0]], bool)
        rest[:] = [[-1, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [1, -1, 0], [1, 1, 0], [0, 0, 0]]
        position[:] = rest
        position[:, 3:5, 1] = -5
        position[1::2, 2, 1] = 0
        fixed[:] = True
        fixed[:, 2] = False
        compliance = np.zeros_like(mass)
        compliance[1::2, 2] = .125
        return dict(timestep=.5, position=position, velocity=velocity, acceleration=acceleration,
                    mass=np.ones_like(mass), rest_position=rest, membership=membership,
                    member_weight=np.ones(membership.shape, np.float32), compliance=compliance,
                    fixed=fixed, valid=valid, iterations=2)
    if case != 'rigid':
        position[:, 4, 0] += .35 + env / 512
        position[:, 5, 2] -= .25
        velocity[:, 2, 1] = .125
        acceleration[:, 3, 0] = -.25
        weights[:, 0, 1:4] = 3
        weights[:, 1, 2] = 0
        fixed[:, 0] = True
    if case == 'weights':
        weights[:, 0, 1:4] = 0
        weights[:, 1, 1] = 2 + env
    if case == 'reverse':
        membership, weights = membership[::-1], weights[:, ::-1]
    if case == 'fixed':
        fixed[:] = True
    if case == 'degenerate':
        valid[:, 2:4] = False
        valid[1::2, 4:] = False
        for array in (rest, position, velocity, acceleration, mass):
            array[~valid] = np.nan
        weights[~(valid[:, None] & membership)] = np.nan
    if case == 'tail':
        fixed[::9] = True
        valid[::5, 5] = False
        weights[:, 1, 1] = 1 + env % 7
        position[-1, 3] += [.5, -.25, .125]
    return dict(timestep=.125, position=position, velocity=velocity, acceleration=acceleration, mass=mass,
                rest_position=rest, membership=membership, member_weight=weights[0] if case == 'rigid' else weights,
                compliance=np.full_like(mass, .0078125), fixed=fixed, valid=valid,
                iterations=2 if case == 'rounds' else 1)


def _diagnostics(frame, projected):
    valid = frame['valid']
    members = valid[:, None] & frame['membership']
    fit = np.where(members, frame['mass'][:, None], 0)
    total = fit.sum(-1, keepdims=True)
    fit /= np.where(total > 0, total, 1)
    rest = np.where(valid[..., None], frame['rest_position'], 0)
    offsets = rest[:, None] - (fit @ rest)[:, :, None]
    center = fit @ projected
    relative = projected[:, None] - center[:, :, None]
    moment = relative.swapaxes(-1, -2) @ (fit[..., None] * offsets)
    scale = abs(moment).max((-2, -1), keepdims=True)
    moment /= np.where(scale > 0, scale, 1)
    minors = np.cross(moment, np.roll(moment, 1, axis=-2))
    solvable = (members.sum(-1) >= 3) & (abs(minors).max((-2, -1)) > EPS)
    rotation = _rotation(moment, 5)
    rotation[~solvable] = np.eye(3, dtype=np.float32)
    goals = center[:, :, None] + offsets @ rotation.swapaxes(-1, -2)
    weights = np.where(members & solvable[..., None] & ~frame['fixed'][:, None], frame['member_weight'], 0)
    total = weights.sum(1)[..., None]
    target = (weights[..., None] * goals).sum(1) / np.where(total > 0, total, 1)
    return rotation, solvable, target, total[..., 0] > 0


def _compare(frame, outputs):
    from neuron_sim.pbd.shape.pbd_overlap_clusters import kernel as device

    expected = pbd_overlap_clusters(**frame)
    rounds = frame['iterations']
    prior = pbd_overlap_clusters(**{**frame, 'iterations': rounds - 1})
    rotation, solvable, target, active = _diagnostics(frame, prior.position)
    np.testing.assert_array_equal(outputs[5][..., 0], solvable.astype(np.int32), strict=True)
    for name, actual, reference in zip(device.BINDING.writes, outputs, (*expected, rotation, solvable, target),
                                       strict=True):
        if name == 'solvable':
            continue
        assert actual.dtype == reference.dtype == np.float32
        actual = actual.reshape(reference.shape)
        scale = 1 + abs(reference.astype(float))
        if name == 'velocity':
            original = np.where(frame['valid'][..., None], frame['position'], 0)
            scale = rounds * (1 + (abs(expected.position.astype(float)) + abs(original)) / frame['timestep'])
        if name == 'multiplier':
            scale = rounds * (1 + abs(prior.multiplier.astype(float)) + abs(reference - prior.multiplier))
        ratio = abs(actual.astype(float) - reference) / (16 * EPS * scale)
        where = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, where, actual[where], reference[where], ratio.max())
        if name in expected._fields:
            assert actual[~active].tobytes() == reference[~active].tobytes(), name
    return outputs


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.pbd.shape.pbd_overlap_clusters import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    cache = {}
    kernels = {}
    folder = tmp_path_factory.mktemp('overlap')
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        patch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        patch.setenv('NKI_LNC1_SHARED_HBM', '0')
        if request.param == 'trn2':
            compiler = compiled.namespace()

        def execute(case):
            if case in cache:
                return cache[case]
            frame = _frame(case)
            rounds = frame.pop('iterations')
            data = device.pack(**frame)
            frame['iterations'] = rounds
            key = frame['membership'].tobytes(), rounds
            if key not in kernels:
                kernels[key] = device.build(frame['membership'], iterations=rounds)
            kernel = kernels[key]
            assert 0 < kernel.sbuf_peak <= CAPACITY
            batches = []
            for index, args in enumerate(kernel.batches(data)):
                if request.param == 'nki':
                    result = kernel.simulate_batch(*args)
                else:
                    art = folder / f'{case}_{index}'
                    art.mkdir()
                    neff, result = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(art),
                                                            simulate_compiled=True)
                    assert Path(neff).stat().st_size > 0
                    counts = {}
                    for line in (art / 'sg00' / 'instruction_stats.txt').read_text().splitlines():
                        cells = line.split('│')
                        if len(cells) >= 3 and cells[2].strip().isdigit():
                            opcode = cells[1].strip()
                            counts[opcode] = counts.get(opcode, 0) + int(cells[2])
                    assert sum(counts.values()) > 0
                assert len(result) == 7
                batches.append(result)
            assert len(batches) == (data.nenv + 127) // 128
            outputs = tuple(np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True))
            cache[case] = _compare(frame, outputs)
            return outputs

        yield execute


@pytest.mark.parametrize('case', CASES)
def test_overlap(run, case):
    result = run(case)
    if case == 'weights':
        before = run('overlap')
        np.testing.assert_array_equal(result[4], before[4])
        assert np.any(result[6][:, 1] != before[6][:, 1])
        assert np.any(result[1][:, 1] != before[1][:, 1])
    if case == 'reverse':
        for index, original in enumerate(run('overlap')):
            reordered = result[index][:, ::-1] if index in (4, 5) else result[index]
            np.testing.assert_array_equal(reordered, original)
    if case == 'tail':
        assert result[1].shape[0] == 129 and np.any(result[1][-1] != result[1][0])
    if case == 'degenerate':
        assert not result[5][:, 0].any() and not result[5][:, 2].any()
    if case == 'fixed':
        assert result[5][:, :2].all() and not result[3].any()
    if case == 'switch':
        np.testing.assert_array_equal(result[5][:, 0, 0], np.arange(7) % 2)


def test_rigid_pose(run):
    rotation = run('rigid')[4][0, :2].reshape(2, 3, 3)
    assert np.all(abs(rotation - ROTATION) <= 16 * EPS * (1 + abs(ROTATION)))


def test_zero_weight_keeps_prediction(run):
    predicted, projected, _, multiplier, _, _, target = run('weights')
    np.testing.assert_array_equal(projected[:, 2], predicted[:, 2])
    assert not multiplier[:, 2].any() and not target[:, 2].any()
    assert np.any(run('overlap')[3][:, 2])


def test_anchors_still_fit(run):
    frame = _frame('fixed')
    rotation = run('fixed')[4]
    frame['valid'][:, 4] = False
    without_anchor = _diagnostics(frame, frame['position'])[0]
    assert np.any(abs(rotation[:, 1].reshape(-1, 3, 3) - without_anchor[:, 1]) > 16 * EPS)
