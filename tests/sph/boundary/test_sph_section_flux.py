"""Compare real NKI and compiled trn2 launches with the reference."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.boundary.sph_section_flux.reference import sph_section_flux
from neuron_sim.sph.boundary.sph_section_flux.reference import sph_section_flux as reference
from tests.support import compiled

BOUND = 16 * float(np.finfo(np.float32).eps)
CASES = ('translated', 'tail', 'oblique', 'sweep', 'reuse', 'edge', 'coplanar', 'third', 'empty', 'adjacent')


def _frames(dtype, nenv=1, size=8):
    env, slot = np.indices((nenv, size))
    label = env * 7 + slot
    pos = np.zeros((nenv, size, 3), dtype)
    pos[..., 0] = (label % 7 - 3) / 4
    pos[..., 1] = (label % 5 - 2) / 4
    pos[..., 2] = np.where(label % 2, 3, -1)
    start = dict(pos=pos, valid=np.ones(slot.shape, bool), particle_id=slot.astype(np.int64),
                 mass=(1 + label % 9).astype(dtype) / 4, heat_capacity=(2 + label % 5).astype(dtype),
                 temperature=(label % 13 - 5).astype(dtype),
                 vel=np.stack((label % 3 - 1, 2 - label % 7, label % 11 - 6), -1).astype(dtype),
                 concentration=np.stack((label % 5, label % 7, label % 9), -1).astype(dtype) / 8)
    end = deepcopy(start)
    end['pos'][..., 2] = np.where(label % 2, -1, 3)
    end['vel'] *= -2
    end['mass'] += dtype(.5)
    end['temperature'] += dtype(3)
    end['heat_capacity'] *= 2
    end['concentration'] = 1 - start['concentration']
    return start, end


def _reference(start, end, center0, center1, half_edges):
    slots = start['valid'].shape
    nenv = slots[0]
    centers = [np.broadcast_to(np.asarray(value, float), (nenv, 3)) for value in (center0, center1)]
    edges = np.broadcast_to(np.asarray(half_edges, float), (nenv, 2, 3))
    expected = dict(direction=np.zeros(slots, np.int8), fraction=np.zeros(slots),
                    position=np.zeros(slots + (3,)), uv=np.zeros(slots + (2,)), count=np.zeros((nenv, 2), np.int64))
    totals = np.zeros((nenv, 2, 5 + start['concentration'].shape[-1]))
    scale = np.zeros_like(totals)
    near = 0

    def inventory(frame, index):
        mass = float(frame['mass'][index])
        return np.array([mass, *(mass * frame['vel'][index].astype(float)),
                         float(frame['heat_capacity'][index]) * float(frame['temperature'][index]),
                         *(mass * frame['concentration'][index].astype(float))])

    for index in np.ndindex(slots):
        if not (start['valid'][index] and end['valid'][index]):
            continue
        if start['particle_id'][index] != end['particle_id'][index]:
            continue
        env = index[0]
        first, second = edges[env]
        origin, target = (frame['pos'][index].astype(float) for frame in (start, end))
        offset = origin - centers[0][env]
        travel = target - origin - (centers[1][env] - centers[0][env])
        normal = np.cross(first, second)
        divisor = travel @ normal
        numerator = -offset @ normal
        threshold = min(abs(numerator), abs(divisor - numerator)) < BOUND * np.linalg.norm(normal)
        if divisor == 0 or not 0 < numerator / divisor <= 1:
            near += int(threshold)
            continue
        time = numerator / divisor
        moment = np.cross(offset, travel)
        local = np.array([-moment @ second, moment @ first]) / divisor
        near += int(threshold or np.min(abs(abs(local) - 1)) < 2 * BOUND)
        if max(abs(local)) > 1:
            continue
        bucket = env, int(divisor < 0)
        expected['direction'][index] = np.sign(divisor)
        expected['fraction'][index] = time
        expected['position'][index] = origin + time * (target - origin)
        expected['uv'][index] = local
        expected['count'][bucket] += 1
        initial = inventory(start, index)
        amount = initial + time * (inventory(end, index) - initial)
        totals[bucket] += amount
        scale[bucket] += abs(amount)
    return expected, totals, scale, near


def _check(start, end, center0=(0, 0, 0), center1=(0, 0, 0), half_edges=((1, 0, 0), (0, 1, 0))):
    dtype = start['pos'].dtype
    geometry = tuple(np.asarray(value, dtype) for value in (center0, center1, half_edges))
    for field in (*start.values(), *end.values(), *geometry):
        field.flags.writeable = False
    expected, totals, scale, near = _reference(start, end, *geometry)
    actual = sph_section_flux(start, end, *geometry)
    maximum = 0.

    def compare(value, reference, magnitude):
        nonlocal maximum
        assert value.shape == reference.shape and value.dtype == dtype
        if dtype == np.float64:
            np.testing.assert_array_equal(value, reference)
        else:
            ratio = abs(value.astype(float) - reference) / (BOUND * (magnitude + 1))
            assert np.all(ratio <= 1), ratio.max()
            maximum = max(maximum, ratio.max(initial=0))

    for name in ('count', 'direction'):
        np.testing.assert_array_equal(actual[name], expected[name], strict=True)
    for name in ('fraction', 'position', 'uv'):
        compare(actual[name], expected[name], abs(expected[name]))
        assert not actual[name][expected['direction'] == 0].any()
    for name, part in [('mass', 0), ('momentum', slice(1, 4)), ('enthalpy', 4), ('species', slice(5, None))]:
        compare(actual[name], totals[..., part], scale[..., part])
        assert not actual[name][expected['count'] == 0].any()
    if dtype == np.float32:
        assert near * 100 <= start['valid'].size
    return actual


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batch(dtype, nenv):
    start, end = _frames(dtype, nenv, 23)
    centers = np.indices((nenv, 3)).sum(0).astype(dtype) % 5
    edges = np.broadcast_to(np.array([[2, 0, 0], [1, 1, 0]], dtype), (nenv, 2, 3)).copy()
    edges[1::2, 1] *= -1
    for frame, center in ((start, centers), (end, -centers)):
        frame['pos'] += center[:, None]
        frame['valid'][::3, ::5] = False
        frame['vel'][~frame['valid']] = np.nan
    _check(start, end, centers, -centers, edges)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('before', 'after', 'sign'), [
    ((0, 0, -2), (0, 0, 0), 1), ((0, 0, 2), (0, 0, 0), -1),
    ((0, 0, 0), (0, 0, 2), 0), ((0, 0, 0), (0, 0, -2), 0),
    ((-2, 0, 0), (2, 0, 0), 0), ((0, 0, 0), (0, 0, 0), 0),
    ((1, -1, 2), (1, -1, -2), -1), ((1, .5, -1), (1, .5, 3), 1),
])
def test_boundary(dtype, before, after, sign):
    start, end = _frames(dtype, size=128)
    start['pos'][0, 0], end['pos'][0, 0] = before, after
    result = _check(start, end)
    assert result['direction'][0, 0] == sign


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_clipping(dtype):
    start, end = _frames(dtype, size=6)
    start['pos'][0] = [[-2, 0, -1], [0, 0, 1], [0, -2, 1], [0, 0, -1], [0, 0, 2], [0, 0, -2]]
    end['pos'][0] = [[2, 0, 1], [0, 3, -1], [0, 2, -1], [-3, 0, 1], [1, 1, 2], [0, 0, -1]]
    np.testing.assert_array_equal(_check(start, end)['direction'], [[1, 0, -1, 0, 0, 0]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_swept_stationary(dtype):
    start, end = _frames(dtype, size=3)
    for frame in (start, end):
        frame['pos'][0] = [[1, 0, 0], [0, 0, 1], [0, 0, -1]]
        frame['vel'].fill(0)
    result = _check(start, end, (-2, 0, -2), (2, 0, 2), [[2, 0, 0], [0, 1, 0]])
    np.testing.assert_array_equal(result['fraction'], [[.5, .75, .25]])
    assert not result['momentum'].any()
    assert result['count'][0, 1] == 3


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_overtake_and_comotion(dtype):
    start, end = _frames(dtype, size=4)
    start['pos'][0] = [[0, 0, 1], [0, 0, 1], [0, 0, -1], [0, 0, 1]]
    end['pos'][0] = [[2, 0, 3], [2, 0, 5], [4, 0, 7], [0, 0, 3]]
    result = _check(start, end, center1=(4, 0, 4), half_edges=[[1.5, 0, 0], [0, 1, 0]])
    np.testing.assert_array_equal(result['direction'], [[-1, 0, 1, 0]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_oblique(dtype):
    start, end = _frames(dtype, size=4)
    edges = np.array([[1, 1, 0], [1, -1, 2]], dtype)
    normal = np.array([1, -1, -1], dtype)
    base = np.array([[.5, -.25], [-.5, .5], [1.5, 0], [0, -1.5]], dtype) @ edges
    start['pos'][0] = base - normal
    end['pos'][0] = base + 3 * normal
    np.testing.assert_array_equal(_check(start, end, half_edges=edges)['direction'], [[1, 1, 0, 0]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_slot_reuse(dtype):
    start, end = _frames(dtype, size=4)
    start['valid'][0, 0] = end['valid'][0, 1] = False
    start['pos'][0, 0] = np.nan
    end['temperature'][0, 1] = np.inf
    end['particle_id'][0, 2] = 55
    np.testing.assert_array_equal(_check(start, end)['direction'], [[0, 0, 0, -1]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_adjacent_frames(dtype):
    start, end = _frames(dtype, size=128)
    events = []
    for left, right in zip([-2, 0, 2, 0], [0, 2, 0, -2], strict=True):
        start, end = deepcopy(end), deepcopy(start)
        start['pos'][0, 0, 2], end['pos'][0, 0, 2] = left, right
        events.append(_check(start, end)['direction'][0, 0])
    assert events == [1, 0, -1, 0]


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_nonbinary(dtype):
    start, end = _frames(dtype, 7, 31)
    start['pos'][..., 2] = -1
    end['pos'][..., 2] = 2
    for frame in (start, end):
        frame['pos'][..., :2] = 0
    end['pos'][..., 0] = 2
    result = _check(start, end)
    assert (result['count'][:, 0] == 31).all()


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_empty(dtype):
    _check(*_frames(dtype, 7, 0))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_degenerate_section(dtype):
    with pytest.raises(ValueError, match='independent'):
        sph_section_flux(*_frames(dtype), [0, 0, 0], [0, 0, 0], [[1, 2, 3], [2, 4, 6]])


def _case(kind):
    envs = {'tail': 129, 'translated': 7, 'reuse': 7, 'third': 7}.get(kind, 1)
    slots = {'edge': 128, 'coplanar': 128, 'adjacent': 128, 'empty': 0, 'tail': 23}.get(kind, 11)
    channels = 1 if kind == 'sweep' else 3
    env, slot = np.indices((envs, slots))
    label = env * 11 + slot
    rng = np.random.default_rng(162)
    pos = np.stack(((label % 5 - 2) / 4, (label % 7 - 3) / 4, np.where(label % 2, 2, -1)), -1).astype('f')
    start = dict(pos=pos, mass=(1 + label % 9).astype('f') / 4, valid=np.ones(slot.shape, bool),
                 particle_id=slot.astype(np.int64) - 2**57, temperature=(label % 11 - 6).astype('f'),
                 heat_capacity=(label % 3 + 1).astype('f'), vel=rng.integers(-8, 9, pos.shape).astype('f') / 4,
                 concentration=rng.integers(0, 9, (*slot.shape, channels)).astype('f') / 8)
    end = deepcopy(start)
    end['pos'][..., 2] = np.where(label % 2, -2, 3)
    end['vel'] *= -2
    end['mass'] += .75
    end['temperature'] += 4
    end['heat_capacity'] *= 2
    end['concentration'] = 1 - start['concentration']
    center0 = center1 = np.zeros(3, 'f')
    edges = np.eye(3, dtype='f')[:2]
    frames = [start, end]
    if kind in ('translated', 'tail'):
        center0 = np.arange(envs * 3, dtype='f').reshape(envs, 3) % 7
        center1 = -center0
        edges = np.tile(np.array([[2, 0, 0], [1, 1, 0]], 'f'), (envs, 1, 1))
        edges[1::2, 1] *= -1
        pos += center0[:, None]
        end['pos'] += center1[:, None]
        end['valid'][::3, ::4] = False
        end['pos'][:, 1, 0] += 8
    elif kind == 'oblique':
        edges = np.array([[1, 1, 0], [1, -1, 2]], 'f')
        base = pos[..., :2] @ edges
        base[:, ::3] += 2 * edges[0]
        pos[:] = base - [1, -1, -1]
        end['pos'][:] = base + [3, -3, -3]
    elif kind == 'sweep':
        center1 = np.array([2, 0, 4], 'f')
        pos[:] = [1, 0, 2]
        end['pos'][:] = pos
        end['pos'][:, 0] += center1
        end['pos'][:, 1] = [1, 0, 3]
    elif kind == 'reuse':
        for index, frame in enumerate(frames):
            frame['valid'][:, index] = False
            for name in ('pos', 'mass', 'temperature', 'vel', 'concentration'):
                frame[name][:, index] = np.nan if index else np.inf
        end['particle_id'][:, 2:6] ^= 1 << np.arange(0, 64, 16)
    elif kind == 'edge':
        pos[:, 0] = end['pos'][:, 0] = [1, -1, -1]
        end['pos'][:, 0, 2] = 1
        pos[:, 1, 0] = end['pos'][:, 1, 0] = 1.125
    elif kind == 'coplanar':
        pos[:, 0, 2] = end['pos'][:, 0, 2] = 0
        end['pos'][:, 0, 0] = 3
    elif kind == 'third':
        pos[..., 2] = -1
        end['pos'][..., 2] = 2
        end['pos'][..., 0] += .5
    elif kind == 'adjacent':
        frames.extend((deepcopy(start), deepcopy(end), deepcopy(start)))
        for frame, height in zip(frames, (-2, 0, 2, 0, -2), strict=True):
            frame['pos'][0, 0, 2] = height
    return frames, (center0, center1, edges)


def _compiled(folder):
    from neuron_sim.runtime import conv as _conv

    compiler = compiled.fresh()

    def launch(leaf, args):
        path = folder / str(len(list(folder.iterdir())))
        path.mkdir()
        assert leaf.sbuf_peak <= _conv.CAPACITY
        neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size
        return outputs

    return launch


def _thresholds(start, end, geometry):
    center0, center1, edges = geometry
    envs = len(start['valid'])
    valid = start['valid'] & end['valid'] & (start['particle_id'] == end['particle_id'])
    env, slot = np.nonzero(valid)
    first, second = np.broadcast_to(edges, (envs, 2, 3))[env].transpose(1, 0, 2)
    normal = np.cross(first, second)
    left = start['pos'][env, slot] - np.broadcast_to(center0, (envs, 3))[env]
    right = end['pos'][env, slot] - np.broadcast_to(center1, (envs, 3))[env]
    before, after = (np.sum(offset * normal, axis=1) for offset in (left, right))
    near = np.minimum(abs(before), abs(after)) < BOUND
    crosses = ((before < 0) & (after >= 0)) | ((before > 0) & (after <= 0))
    weight = before[crosses] / (before[crosses] - after[crosses])
    point = left[crosses] + weight[:, None] * (right[crosses] - left[crosses])
    square = (normal[crosses] ** 2).sum(axis=1)
    for dual in (np.cross(second, normal), np.cross(normal, first)):
        coord = (point * dual[crosses]).sum(axis=1) / square
        near[crosses] |= abs(abs(coord) - 1) < 2 * BOUND
    return np.count_nonzero(near)


def _compare(actual, expected, steps=1):
    assert actual.keys() == expected.keys()
    maximum = 0.
    for name, target in expected.items():
        value = actual[name]
        assert value.dtype == target.dtype and value.shape == target.shape
        if name in ('count', 'direction'):
            np.testing.assert_array_equal(value, target)
            continue
        if name in ('position', 'fraction', 'uv'):
            fixed = (expected['direction'] == 0) | (expected['fraction'] == 1)
            np.testing.assert_array_equal(value[fixed], target[fixed])
        else:
            empty = expected['count'] == 0
            np.testing.assert_array_equal(value[empty], target[empty])
        scale = np.abs(target.astype(float)) + 1
        ratio = np.abs(value.astype(float) - target) / (BOUND * steps * scale)
        assert np.all(ratio <= 1), (name, ratio.max())
        maximum = max(maximum, ratio.max(initial=0.))
    return maximum


@pytest.mark.simulator
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('kind', CASES)
def test_section_flux(kind, level, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sph.boundary.sph_section_flux import kernel as device

    frames, geometry = _case(kind)
    launch = _compiled(tmp_path) if level == 'trn2' else None
    history = expected_history = None
    events = []
    for step, (start, end) in enumerate(zip(frames[:-1], frames[1:], strict=True), 1):
        expected = reference(start, end, *geometry)
        if history is None:
            expected_history = {key: np.zeros_like(expected[key]) for key in
                                ('count', 'mass', 'momentum', 'enthalpy', 'species')}
            if kind == 'adjacent':
                expected_history['count'][:] = [2**48 - 1, 2**32 - 1]
                expected_history['momentum'][:] = [-3, 5, 1]
                history = deepcopy(expected_history)
        for name in expected_history:
            expected_history[name] += expected[name]
        if level == 'nki':
            with _testing.simulator_only():
                result = device.sph_section_flux(start, end, *geometry, history)
        else:
            result = device._run(start, end, *geometry, history, launch)
        history = result.pop('history')
        _compare(result, expected)
        _compare(history, expected_history, step)
        near = _thresholds(start, end, geometry)
        assert near * 100 <= start['valid'].size
        if kind == 'adjacent':
            events.append(result['direction'][0, 0])
    if kind == 'adjacent':
        assert events == [1, 0, -1, 0]
