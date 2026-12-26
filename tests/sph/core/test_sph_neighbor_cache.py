"""Buffered SPH neighbor frames against directed all-pairs sums without a neighbor search, then the kernel.

The kernel cases feed each backend only its own previous cache, including across a tail batch.
"""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.core.sph_neighbor_cache.reference import sph_neighbor_cache


def _scene(dtype, points, nenv=1):
    shape = (nenv, len(points))
    pos = np.zeros((*shape, 3), dtype)
    pos[..., 0] = points
    ids = np.broadcast_to(10 + np.arange(len(points)), shape).copy()
    return dict(pos=pos, mass=(ids - 9).astype(dtype), valid=np.ones(shape, bool), particle_id=ids,
                smoothing_length=np.ones(nenv, dtype), skin=np.full(nenv, 0.5, dtype))


def _all_pairs(points, mass, valid, radius):
    dtype = points.dtype.type
    density = np.zeros_like(mass)
    pairs = []
    norm = dtype(315 / (64 * math.pi)) / (radius * radius * radius)
    particles = [idx for idx, enabled in enumerate(valid) if enabled]
    for first in particles:
        terms = []
        for second in particles:
            dx, dy, dz = points[first] - points[second]
            distance2 = dx * dx + dy * dy + dz * dz
            if distance2 < radius * radius:
                if first < second:
                    pairs.append((first, second))
                factor = dtype(1) - distance2 / (radius * radius)
                terms.append(norm * (factor * factor * factor) * mass[second])
        for term in sorted(terms):
            density[first] += term
    return np.asarray(pairs, np.int32).reshape(-1, 2), density


def _check(scene, expected, previous=None):
    pos, mass = scene['pos'], scene['mass']
    nenv, size = mass.shape
    expected = np.broadcast_to(expected, (nenv,))
    result = sph_neighbor_cache(**scene, cache=previous)
    state = result['cache']
    assert_array_equal(result['rebuild'], expected, strict=True)
    active = scene['valid'] & np.isfinite(mass) & (mass > 0)
    assert_array_equal(state.valid, active, strict=True)
    assert_array_equal(state.pair, result['pair'], strict=True)
    assert state.pair.shape == (nenv, size * (size - 1) // 2, 2)
    assert result['density'].shape == mass.shape
    assert result['density'].dtype == pos.dtype
    assert_array_equal(result['candidate_valid'], state.pair[..., 0] >= 0, strict=True)
    assert result['pair_valid'].shape == state.pair.shape[:2]
    assert result['pair_valid'].dtype == bool
    for env in range(nenv):
        reference = pos[env] if expected[env] else previous.pos[env]
        ids = scene['particle_id'][env] if expected[env] else previous.particle_id[env]
        assert_array_equal(state.pos[env], reference, strict=True)
        assert_array_equal(state.particle_id[env], ids, strict=True)
        radius = np.broadcast_to(scene['smoothing_length'], (nenv,))[env]
        padding = np.broadcast_to(scene['skin'], (nenv,))[env]
        candidates, _ = _all_pairs(reference, mass[env], active[env], radius + padding)
        pairs, density = _all_pairs(pos[env], mass[env], active[env], radius)
        assert_array_equal(state.pair[env, :len(candidates)], candidates, strict=True)
        assert_array_equal(state.pair[env, len(candidates):], -1)
        assert_array_equal(state.pair[env, result['pair_valid'][env]], pairs, strict=True)
        assert_array_equal(result['density'][env], density, strict=True)
    return state


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_approach_and_separate(dtype):
    scene = _scene(dtype, [0, 1.25, -0.5])
    cache = _check(scene, True)
    for shift in (0.1875, 0.125, -0.0625, 0.25):
        scene['pos'][0, :2, 0] = [shift, 1.25 - shift]
        cache = _check(scene, False, cache)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_cross_buffer_cumulative(dtype):
    scene = _scene(dtype, [0, 1.5])
    cache = _check(scene, True)
    for step in range(1, 8):
        scene['pos'][0, :, 0] += dtype([0.09375, -0.09375])
        cache = _check(scene, step in (3, 6), cache)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_diagonal_displacement(dtype):
    scene = _scene(dtype, [0, 0.75])
    cache = _check(scene, True)
    scene['pos'][0, 1] += dtype([0, 0.1875, 0.1875])
    _check(scene, True, cache)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_identity_and_membership(dtype):
    scene = _scene(dtype, [0, 0, 0.125], 3)
    cache = _check(scene, True)
    scene['particle_id'][0, :2] = [11, 10]
    scene['particle_id'][1, 2] = 42
    scene['valid'][2, 1] = False
    cache = _check(scene, True, cache)
    scene['pos'][2, 1] = np.nan
    scene['particle_id'][2, 1] = -1
    cache = _check(scene, False, cache)
    scene['pos'][2, 1] = 0
    scene['particle_id'][2, 1] = 17
    scene['valid'][2, 1] = True
    _check(scene, [False, False, True], cache)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mass_updates(dtype):
    scene = _scene(dtype, [0, 0.5, 0.625, 0.75], 2)
    cache = _check(scene, True)
    scene['mass'][0] *= 3
    scene['mass'][1, :3] = [np.nan, 0, -1]
    cache = _check(scene, [False, True], cache)
    scene['mass'][1] = 2
    _check(scene, [False, True], cache)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_radius_and_skin(dtype):
    scene = _scene(dtype, [0, 0.75, 1.625], 4)
    cache = _check(scene, True)
    scene['smoothing_length'][:2] = [1.75, 0.625]
    scene['skin'][2] = 0.125
    cache = _check(scene, [True, True, True, False], cache)
    _check(scene, False, cache)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_skin(dtype):
    scene = _scene(dtype, [0, 1, 1.125])
    scene.update(skin=dtype(0), smoothing_length=dtype(1))
    cache = _check(scene, True)
    cache = _check(scene, False, cache)
    scene['pos'][0, 1, 0] -= dtype(0.0625)
    _check(scene, True, cache)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv,size', [(0, 4), (3, 0), (1, 1), (7, 5)])
def test_empty_and_singleton(dtype, nenv, size):
    scene = _scene(dtype, range(size), nenv)
    if size > 1:
        scene['valid'][:] = False
        scene['pos'][:] = np.nan
    cache = _check(scene, True)
    _check(scene, False, cache)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_resize_and_branch(dtype):
    scene = _scene(dtype, [0, 0.875])
    cache = _check(scene, True)
    scene['pos'][0, 1, 0] = 3
    _check(scene, True, cache)
    _check(_scene(dtype, [0, 0.875]), False, cache)
    _check(_scene(dtype, [0, 0.875, 0.5]), True, cache)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_only_invalidated_rows_search_cells(dtype):
    scene = _scene(dtype, [0, 0.75, 1.5], 7)
    cache = _check(scene, True)
    scene['pos'][:, 0, 0] += dtype(0.125)
    with patch('neuron_sim.sph.core.sph_neighbor_cache.reference.sph_cell_neighbors',
               wraps=sph_cell_neighbors) as search:
        cache = _check(scene, False, cache)
        search.assert_not_called()
        scene['pos'][5, 0, 0] += dtype(0.25)
        _check(scene, np.arange(7) == 5, cache)
        search.assert_called_once()
        assert_array_equal(search.call_args.args[0], scene['pos'][5:6], strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_environments(dtype):
    scene = _scene(dtype, range(8), 129)
    rng = np.random.default_rng(2901)
    scene['pos'][:] = rng.uniform(-0.875, 0.875, scene['pos'].shape)
    scene['mass'][:] = rng.uniform(0.25, 2, scene['mass'].shape)
    scene['valid'][:, 3:] = rng.random((129, 5)) > 0.3
    scene['smoothing_length'][:] = rng.uniform(0.5, 1.25, 129)
    cache = _check(scene, True)
    group = np.arange(129) % 4
    scene['pos'][group == 0, 0, 2] += dtype(0.375)
    scene['pos'][group == 1, 1, 1] -= dtype(0.1875)
    scene['particle_id'][group == 2, 2] += 20
    cache = _check(scene, group % 2 == 0, cache)
    scene['pos'][:, 1, 1] -= dtype(0.125)
    _check(scene, group == 1, cache)


CASES = ('holes', 'cumulative', 'diagonal', 'identity', 'membership', 'mass', 'radius', 'skin',
         'zero_skin', 'coincident', 'inactive', 'boundary', 'single', 'empty', 'mixed', 'tail')


def _frames(case):
    nenv = {'tail': 129, 'mixed': 7, 'identity': 3, 'radius': 4, 'membership': 2}.get(case, 1)
    points = {'holes': [0, 1.25, -.5], 'cumulative': [0, 1.5], 'boundary': [0, 1, 1.5],
              'coincident': [0, 0, 0, 0], 'single': [0], 'empty': [], 'mass': [0, .25, .5, .75],
              'radius': [0, .75, 1.625], 'mixed': [0, .5, 1, 1.5, 2]}.get(case, [0, .75, 1.25])
    shape = nenv, len(points)
    pos = np.zeros((*shape, 3), np.float32)
    pos[..., 0] = points
    ids = np.arange(pos.shape[0] * pos.shape[1], dtype=np.int64).reshape(shape) + 2**54
    valid = np.ones(shape, bool)
    mass = np.arange(1, ids.size + 1, dtype=np.float32).reshape(shape)
    radius = np.ones(nenv, np.float32)
    skin = np.full(nenv, .5, np.float32)
    if case == 'mixed':
        rng = np.random.default_rng(129)
        pos[:] = rng.uniform(-.8, .8, pos.shape)
        mass[:] = rng.uniform(.25, 2., shape)
        radius[:] = rng.uniform(.5, 1.25, nenv)
        valid[:, 3:] = rng.random((nenv, 2)) > .3
    elif case == 'inactive':
        valid[:] = False
        pos[:] = np.nan
    elif case == 'zero_skin':
        skin[:] = 0
    for step in range(3):
        if case == 'holes':
            shift = (0, .1875, .0625)[step]
            pos[0, :2, 0] = [shift, 1.25 - shift]
        elif case == 'cumulative':
            pos[0, :, 0] = [.15625 * step, 1.5 - .15625 * step]
        elif case == 'diagonal':
            pos[0, 1, 1:] = step * .09375
        elif case == 'identity' and step == 1:
            ids[0, :2] = ids[0, 1::-1]
            ids[1, 2] = -2**63
        elif case == 'membership':
            valid[0, 1] = step != 1
            pos[0, 1, 0] = (.75, np.nan, .375)[step]
        elif case == 'mass' and step:
            mass[0] = [np.nan, np.inf, -1, 0] if step == 1 else [4, 2, 3, 1]
        elif case == 'radius' and step == 1:
            radius[:2] = [1.75, .625]
            skin[2] = .125
        elif case == 'skin':
            skin[:] = (.5, .125, .375)[step]
        elif case == 'zero_skin' and step == 2:
            pos[0, 2, 0] = .5
        elif case == 'coincident':
            mass[0, 2] *= 2
        elif case == 'inactive':
            ids += 1
        elif case == 'boundary':
            pos[0, 0, 0] = (0, .25, .2501)[step]
        elif case == 'single':
            mass[:] = (2, 3, 0)[step]
        elif case == 'empty':
            radius[:] = (1, 1, 2)[step]
        elif case in ('mixed', 'tail') and step:
            pos[::4, 0, 2] += .375
            pos[1::4, 1, 1] -= .15625
            ids[2::4, 2] += 1
            radius[-1] = (1.375, .625)[step - 1]
        yield pos, mass, valid, ids, radius, skin


def _compare(actual, expected):
    for name in ('rebuild', 'pair', 'candidate_valid', 'pair_valid'):
        assert_array_equal(actual[name], expected[name], strict=True, err_msg=name)
    for name in expected['cache']._fields:
        assert_array_equal(getattr(actual['cache'], name), getattr(expected['cache'], name), strict=True, err_msg=name)
    density = actual['density']
    reference = expected['density'].astype(np.float64)
    assert density.dtype == np.float32 and density.shape == reference.shape
    ratio = np.abs(density - reference) / ((np.abs(reference) + 1) * (16 * np.finfo(np.float32).eps))
    assert np.all(ratio <= 1), ratio.max()
    return ratio.max(initial=0)


def _sequence(case, launch=None):
    from neuron_sim.sph.core.sph_neighbor_cache import kernel as device

    cache = reference = None
    worst = 0.
    for args in _frames(case):
        expected = sph_neighbor_cache(*args, reference)
        actual = device.run(*args, cache, launch=launch)
        worst = max(worst, _compare(actual, expected))
        cache, reference = actual['cache'], expected['cache']


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    _sequence(case)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiler(case, tmp_path):
    from tests.support import compiled

    compiler = compiled.fresh()
    batches = []

    def launch(kernel, *args):
        folder = tmp_path / str(len(batches))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size
        batches.append(neff)
        return outputs

    _sequence(case, launch)
    assert len(batches) == (6 if case == 'tail' else 3)


@pytest.mark.simulator
def test_nki_skipped_rebuild(monkeypatch):
    from neuron_sim.sph.core.sph_neighbor_cache import kernel as device

    update = device._update

    def skip(cx, *args):
        bit = update(cx, *args)
        cx.issue('fill', bit, bit, 0.)
        return bit

    frames = _frames('cumulative')
    first = next(frames)
    cache = device.run(*first)['cache']
    reference = sph_neighbor_cache(*first)['cache']
    next(frames)
    last = next(frames)
    monkeypatch.setattr(device, '_update', skip)
    result = device.run(*last, cache)
    expected = sph_neighbor_cache(*last, reference)
    assert expected['pair_valid'].all() and not result['pair_valid'].any()
    with pytest.raises(AssertionError, match='rebuild'):
        _compare(result, expected)
