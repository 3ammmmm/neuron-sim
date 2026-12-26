"""Independent geometry and sequential XPBD checks for a sampled chain, then the same ordered chain cases on
NKI and compiled trn2 instructions.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.chains.pbd_chain_curvature.reference import _curvature_geometry, pbd_chain_curvature
from neuron_sim.pbd.chains.pbd_chain_curvature.reference import pbd_chain_curvature as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, scale=None, rounds=1):
    assert actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    bound = 16 * np.finfo(actual.dtype).eps * rounds * (scale + 1)
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1


def _exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def _value(points, lengths):
    left, middle, right = points
    incoming = middle - left
    outgoing = right - middle
    return 2 * (outgoing / math.hypot(*outgoing) - incoming / math.hypot(*incoming)) / sum(lengths)


@pytest.mark.parametrize('points', [
    [[-1, 0, 0], [0, 0, 0], [3, 0, 0]],
    [[1, 2, -1], [-0.5, 1, 0.5], [2, 0, 1]],
    [[2, 0, 0], [0, 2, 0], [-2, 0, 0]],
])
def test_three_node_derivative(points, dtype):
    points = np.array(points, dtype=dtype)
    lengths = np.array([0.75, 2.5], dtype=dtype)
    value, jacobian = _curvature_geometry(points[None], lengths[None])
    assert value.dtype == jacobian.dtype == dtype
    points = points.astype(float)
    lengths = lengths.astype(float)
    _reference_check(value[0], _value(points, lengths))
    step = np.finfo(float).eps ** 0.2
    derivative = np.empty((3, 3, 3))
    for node, axis in np.ndindex(3, 3):
        offset = np.zeros_like(points)
        offset[node, axis] = step
        samples = [_value(points + factor * offset, lengths) for factor in (-2, -1, 1, 2)]
        derivative[node, :, axis] = (samples[0] - 8 * samples[1] + 8 * samples[2] - samples[3]) / (12 * step)
    if dtype == np.float64:
        np.testing.assert_allclose(jacobian[0], derivative, atol=16 * step**4, rtol=0)
    else:
        _reference_check(jacobian[0], derivative)


def test_common_rotation(dtype):
    points = np.array([[1, -1, 0], [2, 0, 1], [0, 1, 3]], dtype=float)
    rotation = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]], dtype=float) / 3
    target = np.array([0.5, -0.25, 1])
    lengths = np.array([[1, 3]], dtype=dtype)
    rotated = (points @ rotation.T).astype(dtype)
    value, jacobian = _curvature_geometry(rotated[None], lengths)
    expected = rotation @ (_value(points, lengths[0].astype(float)) - target)
    _reference_check(value[0] - (rotation @ target).astype(dtype), expected)
    original = _curvature_geometry(points[None].astype(dtype), lengths)[1]
    _reference_check(jacobian, rotation @ original.astype(float) @ rotation.T)


def _case(dtype, points, closed=False, count=1):
    position = np.repeat(np.array(points, dtype=dtype)[None], count, axis=0)
    shape = position.shape[:2]
    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones(shape, dtype),
                target_curvature=np.zeros_like(position),
                reference_length=np.ones((count, len(points) - 1 + int(closed)), dtype),
                compliance=np.zeros(shape, dtype), chain=np.arange(len(points)), closed=closed,
                valid=np.ones(shape, bool), constraint_valid=np.ones(shape, bool), iterations=3)


@pytest.mark.parametrize('closed', [False, True])
def test_circle_roundoff(dtype, closed):
    points = [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]
    case = _case(dtype, points, closed)
    case['reference_length'].fill(np.sqrt(dtype(2)))
    case['target_curvature'][:] = -case['position']
    if not closed:
        case['target_curvature'][:, [0, -1]] = np.nan
    _replay(case)


@pytest.mark.parametrize('closed', [False, True])
def test_circle_zero_error(dtype, closed):
    case = _case(dtype, [[1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0]], closed)
    case['reference_length'].fill(2)
    case['target_curvature'][:] = -case['position'] / 2
    if not closed:
        case['target_curvature'][:, [0, -1]] = np.nan
    result = pbd_chain_curvature(**case)
    _exact(result.position, case['position'])
    _exact(result.velocity, case['velocity'])
    _exact(result.multiplier, np.zeros_like(result.multiplier))


@pytest.mark.parametrize('compliance', [0, 0.25])
def test_straight_last_component(dtype, compliance):
    case = _case(dtype, [[-1, 0, 0], [0, 0, 0], [2, 0, 0]])
    case['iterations'] = 1
    case['reference_length'][:] = [1, 3]
    case['inv_mass'][:] = [1, 0, 2]
    case['compliance'].fill(compliance)
    case['target_curvature'][0, 1] = [3, 0, 0.375 + 4 * compliance]
    result = pbd_chain_curvature(**case)
    displacement = np.zeros_like(result.position)
    displacement[0, [0, 2], 2] = 0.5
    _exact(result.position, case['position'] + displacement)
    _exact(result.velocity, displacement * 2)
    expected = np.zeros_like(result.multiplier)
    expected[0, 1, 2] = 1
    _exact(result.multiplier, expected)


@pytest.mark.parametrize('reason', ['straight', 'fixed', 'current', 'reference', 'disabled', 'padding', 'short'])
def test_no_response(dtype, reason):
    points = [[0, 0, 0], [1, 0, 0], [4, 0, 0]]
    case = _case(dtype, points[:2] if reason == 'short' else points)
    case['compliance'].fill(0.2)
    if reason != 'straight':
        case['target_curvature'].fill(1)
    if reason == 'fixed':
        case['inv_mass'].fill(0)
        case['velocity'].fill(2)
    elif reason == 'current':
        case['position'][0, 2] = case['position'][0, 1]
    elif reason == 'reference':
        case['reference_length'][0, 0] = 0
    elif reason == 'disabled':
        case['constraint_valid'].fill(False)
        case['target_curvature'].fill(np.nan)
    elif reason == 'padding':
        case['valid'][0, 2] = False
        case['position'][0, 2] = np.nan
    with np.errstate(all='raise'):
        result = pbd_chain_curvature(**case)
    _exact(result.position, np.where(case['valid'][..., None], case['position'], dtype(0)))
    _exact(result.velocity, np.zeros_like(result.velocity))
    _exact(result.multiplier, np.zeros_like(result.multiplier))


def _reference(case, env):
    def row(name):
        return case[name][env].astype(float)

    dt = float(case['timestep'])
    chain = case['chain']
    valid = case['valid'][env]
    weights = row('inv_mass')
    moving = valid & (weights > 0)
    start = row('position')
    predicted = np.where(valid[:, None], start, 0)
    predicted[moving] += dt * (row('velocity') + dt * row('acceleration'))[moving]
    points = predicted.copy()
    target = row('target_curvature')
    multiplier = np.zeros_like(target)
    lengths = row('reference_length')
    alpha = row('compliance') / dt**2
    for _ in range(case['iterations']):
        for center, middle in enumerate(chain):
            if not case['closed'] and center in (0, len(chain) - 1):
                continue
            left = chain[center - 1]
            right = chain[(center + 1) % len(chain)]
            nodes = [left, middle, right]
            if not case['constraint_valid'][env, center] or not valid[nodes].all():
                continue
            reference = lengths[[center - 1, center]]
            for axis, basis in enumerate(np.eye(3)):
                edges = [points[middle] - points[left], points[right] - points[middle]]
                if min(reference) == 0 or any(not edge.any() for edge in edges):
                    continue
                error = _value(points[nodes], reference)[axis] - target[center, axis]
                ends = [2 * (basis * (edge @ edge) - edge * edge[axis]) / (sum(reference) * math.hypot(*edge)**3)
                        for edge in edges]
                gradients = [ends[0], -sum(ends), ends[1]]
                response = sum(weights[node] * (grad @ grad) for node, grad in zip(nodes, gradients, strict=True))
                if response == 0:
                    continue
                change = -(error + alpha[center] * multiplier[center, axis]) / (response + alpha[center])
                multiplier[center, axis] += change
                for node, grad in zip(nodes, gradients, strict=True):
                    points[node] += weights[node] * grad * change
    velocity = np.zeros_like(points)
    velocity[moving] = (points[moving] - start[moving]) / dt
    return predicted, points, velocity, multiplier


def _replay(case):
    expected = [_reference(case, env) for env in range(len(case['position']))]
    result = pbd_chain_curvature(**case)
    rounds = max(1, case['iterations'])
    for field, actual, values in zip(result._fields, result, zip(*expected, strict=True), strict=True):
        assert actual.dtype == case['position'].dtype
        reference = np.stack(values)
        if field == 'velocity':
            final = np.stack([entry[1] for entry in expected])
            scale = (abs(final) + abs(case['position'].astype(float))) / case['timestep']
            _reference_check(actual, reference, scale, rounds)
        else:
            _reference_check(actual, reference)
    fixed = case['valid'] & (case['inv_mass'] == 0)
    _exact(result.position[fixed], case['position'][fixed])
    _exact(result.velocity[fixed], np.zeros_like(result.velocity[fixed]))
    padding = ~case['valid']
    for vectors in result[:3]:
        _exact(vectors[padding], np.zeros_like(vectors[padding]))
    present = case['valid'][:, case['chain']]
    enabled = present & np.roll(present, 1, axis=1) & np.roll(present, -1, axis=1) & case['constraint_valid']
    if not case['closed']:
        enabled[:, [0, -1]] = False
    _exact(result.multiplier[~enabled], np.zeros_like(result.multiplier[~enabled]))
    return result


@pytest.mark.parametrize('closed,count,iterations', [(False, 1, 0), (True, 7, 1), (False, 129, 3), (True, 129, 4)])
def test_reference_ordered_sweep(dtype, closed, count, iterations):
    case = _case(dtype, [[1, 1, 0], [0, 0, 0], [-1, 1, 1], [1, 2, 2], [-1, 0, 0]], closed, count)
    case['chain'] = np.array([1, 0, 3, 2, 4])
    case['iterations'] = iterations
    rng = np.random.default_rng(70)
    for field in ('velocity', 'acceleration', 'target_curvature'):
        case[field][:] = rng.uniform(-0.25, 0.25, case[field].shape)
    case['inv_mass'][:] = [0.5, 0, 1, 1.5, 0.75]
    case['inv_mass'][::3, 4] = 0
    case['valid'][1::5, 0] = False
    case['constraint_valid'][2::4, 3] = False
    case['compliance'][:] = rng.uniform(0.3, 1, case['compliance'].shape)
    case['reference_length'][:] = rng.uniform(0.75, 2, case['reference_length'].shape)
    for array in case.values():
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    _replay(case)


def test_changing_target(dtype):
    case = _case(dtype, [[-1, 0, 0], [0, 0, 0], [1, 0, 0]])
    case['compliance'].fill(0.5)
    for target in ([0, 0.5, 0.25], [0, -0.25, 0.5]):
        case['target_curvature'][0, 1] = target
        result = _replay(case)
        case.update(position=result.position, velocity=result.velocity)


@pytest.mark.parametrize('field,value', [('chain', [1, 1, 0]), ('chain', [0, 1, 3]), ('iterations', -1),
                                         ('timestep', 0), ('reference_length', -1), ('compliance', -1),
                                         ('target_curvature', np.inf)])
def test_invalid_parameters(field, value):
    case = _case(np.float64, np.eye(3))
    if field in ('reference_length', 'compliance', 'target_curvature'):
        case[field].fill(value)
    else:
        case[field] = value
    with pytest.raises(ValueError):
        pbd_chain_curvature(**case)


def _kernel_check(case, result, expected, dynamic, active):
    moving = case['valid'] & (case['inv_mass'] > 0)
    present = case['valid'][:, case['chain']]
    enabled = present & np.roll(present, 1, axis=1) & np.roll(present, -1, axis=1) & case['constraint_valid']
    if not case['closed']:
        enabled[:, [0, -1]] = False
    for physical, mask in ((dynamic, moving), (active, enabled)):
        np.testing.assert_array_equal(physical, mask[..., None].astype(np.int32), strict=True)
    for name, actual, wanted in zip(expected._fields, result, expected, strict=True):
        assert actual.dtype == wanted.dtype == np.float32 and actual.shape == wanted.shape
        scale = abs(wanted.astype(float))
        rounds = 1
        if name == 'velocity':
            start = np.where(moving[..., None], case['position'], 0).astype(float)
            scale = (abs(expected.position.astype(float)) + abs(start)) / case['timestep']
            rounds = max(1, case['iterations'])
        bound = 16 * np.finfo(np.float32).eps * rounds * (scale + 1)
        ratio = abs(actual.astype(float) - wanted) / bound
        assert ratio.max() <= 1, name
        exact = ~enabled if name == 'multiplier' else ~moving
        assert actual[exact].tobytes() == wanted[exact].tobytes(), name


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.pbd.chains.pbd_chain_curvature import kernel as curvature
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import compile_trn2, instruction_counts

    def execute(case, kernel=None, label='first'):
        expected = reference(**case)
        model, packed = curvature.prepare(**case)
        if kernel is None:
            kernel = curvature.build(model)
        assert kernel.sbuf_peak <= 212984
        batches = []
        for index, args in enumerate(kernel.batches(packed)):
            if request.param == 'nki':
                outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / f'{label}-{index}'
                folder.mkdir()
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                instruction_counts(folder)
            assert len(outputs) == 6 and all(array.shape[:2] == (128, 1) for array in outputs)
            batches.append(outputs)
        assert len(batches) == (packed.nenv + 127) // 128
        arrays = [np.concatenate(parts)[:packed.nenv, 0] for parts in zip(*batches, strict=True)]
        result = curvature.ChainCurvatureStep(*arrays[:4])
        _kernel_check(case, result, expected, *arrays[4:])
        return result, kernel

    return execute


@pytest.mark.parametrize('softness', [0., .25])
def test_straight(run, softness):
    case = _case(np.float32, [[-1, 0, 0], [0, 0, 0], [2, 0, 0]])
    case['iterations'] = 1
    case['reference_length'][:] = [1, 3]
    case['inv_mass'][:] = [1, 0, 2]
    case['compliance'].fill(softness)
    case['target_curvature'][0, 1] = [3, 0, .375 + 4 * softness]
    result, _ = run(case)
    np.testing.assert_array_equal(result.multiplier[0, 1], [0, 0, 1])
    np.testing.assert_array_equal(result.velocity[0, :, 2], [1, 0, 1])


def _ordered(count, closed, iterations):
    case = _case(np.float32, [[1, 1, 0], [0, 0, 0], [-1, 1, 1], [1, 2, 2], [-1, 0, 0]], closed, count)
    case['chain'] = np.array([1, 0, 3, 2, 4])
    case['iterations'] = iterations
    rng = np.random.default_rng(70)
    for field in ('velocity', 'acceleration', 'target_curvature'):
        case[field][:] = rng.uniform(-.25, .25, case[field].shape)
    case['inv_mass'][:] = [.5, 0, 1, 1.5, .75]
    case['inv_mass'][::3, 4] = 0
    case['valid'][1::5, 0] = False
    case['constraint_valid'][2::4, 3] = False
    case['compliance'][:] = rng.uniform(.3, 1, case['compliance'].shape)
    case['reference_length'][:] = rng.uniform(.75, 2, case['reference_length'].shape)
    return case


@pytest.mark.parametrize('count,closed,iterations', [(7, False, 0), (7, True, 1), (129, False, 2)])
def test_kernel_ordered_sweep(run, count, closed, iterations):
    run(_ordered(count, closed, iterations))


def test_degenerate_and_inactive(run):
    case = _case(np.float32, [[0, 0, 0], [1, 0, 0], [4, 0, 0]], count=7)
    case['iterations'] = 1
    case['target_curvature'].fill(1)
    case['compliance'].fill(.25)
    case['inv_mass'][0] = 0
    case['velocity'][0] = 2
    case['position'][1, 2] = case['position'][1, 1]
    case['reference_length'][2, 0] = 0
    case['constraint_valid'][3] = False
    case['valid'][4, 0] = False
    case['position'][4, 0] = np.nan
    case['inv_mass'][4, 0] = np.nan
    for field in ('target_curvature', 'compliance', 'reference_length'):
        case[field][3:5] = np.nan
    case['target_curvature'][5, 1] = [1, 0, 0]
    result, _ = run(case)
    for actual, wanted in zip(result, reference(**case), strict=True):
        assert actual[:6].tobytes() == wanted[:6].tobytes()
    assert result.multiplier[6].any()


def test_short_chain(run):
    case = _case(np.float32, [[2, 0, 1], [0, 0, 0]], count=7)
    case['velocity'][:, 0] = [1, 0, -1]
    case['target_curvature'].fill(np.nan)
    result, _ = run(case)
    np.testing.assert_array_equal(result.position, result.predicted_position)


def test_axial_zero_response(run):
    case = _case(np.float32, [[0, 0, 0], [1, 0, 0], [2, 0, 0]], count=128)
    case['iterations'] = 1
    lengths = np.linspace(.1, 10, 128, dtype=np.float32)
    case['position'][:, 1, 0] = lengths
    case['position'][:, 2, 0] = lengths * 2
    case['target_curvature'][:, 1, 0] = 1
    result, _ = run(case)
    assert result.position.tobytes() == case['position'].tobytes()
    assert not result.multiplier.any()


def test_rebind(run):
    case = _case(np.float32, [[-1, 0, 0], [0, 0, 0], [1, 0, 0], [1, 1, 1]])
    case['iterations'] = 2
    case['chain'] = np.array([0, 1, 2])
    for field in ('reference_length', 'target_curvature', 'compliance', 'constraint_valid'):
        case[field] = case[field][:, :-1]
    case['compliance'].fill(.5)
    case['target_curvature'][0, 1] = [0, .5, .25]
    first, kernel = run(case)
    case.update(position=first.position, velocity=first.velocity)
    case['target_curvature'][0, 1] = [0, -.25, .5]
    second, _ = run(case, kernel, 'target')
    case['chain'] = np.array([3, 0, 2])
    third, _ = run(case, kernel, 'chain')
    assert not np.array_equal(second.position, third.position)


@pytest.mark.simulator
def test_wrong_center_order(run, monkeypatch):
    from neuron_sim.pbd.chains.pbd_chain_curvature import kernel as curvature
    case = _ordered(7, False, 1)
    centers = curvature._centers
    monkeypatch.setattr(curvature, '_centers', lambda model: centers(model)[::-1])
    with pytest.raises(AssertionError, match='^position'):
        run(case)


@pytest.mark.simulator
def test_nki_entry():
    from neuron_sim.pbd.chains.pbd_chain_curvature import kernel as curvature
    case = _ordered(7, False, 1)
    result = curvature.pbd_chain_curvature(**case)
    for actual, expected in zip(result, reference(**case), strict=True):
        assert np.all(abs(actual.astype(float) - expected) <= 16 * np.finfo(np.float32).eps * (abs(expected) + 1))
    case['chain'][1] = case['chain'][0]
    with pytest.raises(ValueError):
        curvature.pbd_chain_curvature(**case)
