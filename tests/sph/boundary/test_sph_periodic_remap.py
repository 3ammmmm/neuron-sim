"""Replay dynamic SPH clouds through both NKI and compiler-side simulation."""

import inspect
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.sph.boundary.sph_periodic_remap import reference as numpy_ref
from neuron_sim.sph.boundary.sph_periodic_remap.static import BINDING, STAGES
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def cloud(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], kind), count, axis=0)

    return dict(pos=batch([[.125, 0, 0], [3.875, .25, 0], [2, 2, 2], [np.nan]*3]),
                vel=batch([[1, -2, 4], [-3, 1, 2], [2, 0, -1], [np.inf]*3]),
                mass=batch([2, 3, 5, np.nan]), valid=batch([1, 1, 1, 0], bool),
                particle_id=batch([2**40, 9, 17, -1], np.int64),
                target_pos=batch([[3.75, 0, 0], [.25, .125, 0], [1.5, 0, 0], [np.nan]*3, [4, 0, 0]]),
                target_valid=batch([1, 1, 1, 0, 1], bool), origin=np.zeros(3, dtype),
                box_size=np.array([4, 6, 8], dtype), periodic=np.ones(3, bool), smoothing_length=dtype(1))


def reference_check(actual, expected, dtype, scale=None):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(dtype).eps * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound, initial=0)
    assert ratio <= 1


def verify(state):
    result = numpy_ref.run(**state)
    assert tuple(result) == BINDING.writes
    dtype = state['pos'].dtype.type
    size = state['box_size'].astype(float)
    lower = state['origin'].astype(float)
    axes = state['periodic']
    radius = float(state['smoothing_length'])
    images = np.array(list(product(*[(0, -1, 1) if axis else (0,) for axis in axes]))) * size
    distances = []

    def canonical(point):
        point = point.astype(float)
        for axis in np.flatnonzero(axes):
            while point[axis] < lower[axis]:
                point[axis] += size[axis]
            while point[axis] >= lower[axis] + size[axis]:
                point[axis] -= size[axis]
        return point

    def nearest(first, second):
        candidates = first - (second + images)
        squared = np.einsum('ij,ij->i', candidates, candidates)
        best = np.argmin(squared)
        distances.append(squared[best])
        return candidates[best], max(radius**2 - squared[best], 0.)**3

    valid = state['valid']
    batch, sources = valid.shape
    targets = state['target_valid'].shape[1]
    ids = np.full((batch, sources, targets), -1, np.int64)
    delta = np.zeros((*ids.shape, 3))
    weights = np.zeros(ids.shape)
    positions = np.zeros((batch, targets, 3))
    amounts = np.zeros((batch, sources, 4))
    for env in range(batch):
        for target in np.flatnonzero(state['target_valid'][env]):
            positions[env, target] = canonical(state['target_pos'][env, target])
        for source in np.flatnonzero(valid[env]):
            point = canonical(state['pos'][env, source])
            velocity = state['vel'][env, source].astype(float)
            amounts[env, source] = float(state['mass'][env, source]) * np.r_[1., velocity]
            for target in np.flatnonzero(state['target_valid'][env]):
                offset, value = nearest(point, positions[env, target])
                if value:
                    ids[env, source, target] = state['particle_id'][env, source]
                    delta[env, source, target] = offset
                    weights[env, source, target] = value
            total = sum(weights[env, source])
            if total:
                weights[env, source] /= total

    covered = (ids >= 0).any(axis=2)
    missing = valid & ~covered
    active = (ids >= 0).any(axis=1)
    positions[~active] = 0
    contributions = weights[..., None] * amounts[:, :, None]
    received = contributions.sum(axis=1)
    leftover = (missing[..., None] * amounts).sum(axis=1)
    velocity = np.zeros_like(positions)
    velocity[active] = received[active, 1:] / received[active, :1]
    neighbors = np.full((batch, targets, targets), -1, np.int32)
    offsets = np.zeros((*neighbors.shape, 3))
    density = np.zeros(active.shape)
    for env, first in zip(*np.nonzero(active), strict=True):
        for second in np.flatnonzero(active[env]):
            offset, value = nearest(positions[env, first], positions[env, second])
            if value:
                neighbors[env, first, second] = second
                offsets[env, first, second] = offset
                density[env, first] += received[env, second, 0] * value * 315 / (64 * np.pi * radius**9)

    if dtype == np.float32:
        near = np.count_nonzero(np.abs(np.array(distances) - radius**2) < 16 * np.finfo(dtype).eps * (radius**2 + 1))
        assert near <= .01 * len(distances)
    exact = dict(source_id=ids, source_covered=covered, unallocated=missing, committed=active.any(axis=1),
                 valid=active, neighbor_id=neighbors, neighbor_valid=neighbors >= 0)
    for name, expected in exact.items():
        np.testing.assert_array_equal(result[name], expected, strict=True)
    floats = dict(displacement=delta, source_weight=weights, pos=positions, mass=received[..., 0],
                  momentum=received[..., 1:], vel=velocity, unallocated_mass=leftover[:, 0],
                  unallocated_momentum=leftover[:, 1:], neighbor_displacement=offsets, density=density)
    for name, expected in floats.items():
        assert result[name].dtype == dtype
        reference_check(result[name], expected, dtype)
        np.testing.assert_array_equal(result[name][expected == 0], 0)
    for name, columns in [('mass', 0), ('momentum', slice(1, None))]:
        total = result[name].sum(axis=1, dtype=float) + result['unallocated_' + name]
        reference_check(total, amounts.sum(axis=1)[..., columns], dtype, np.abs(amounts).sum(axis=1)[..., columns])
    return result


def test_binding(dtype):
    assert BINDING is numpy_ref.BINDING and BINDING.segment == 'sph_periodic_remap' and STAGES == ()
    assert BINDING.reads == tuple(inspect.signature(numpy_ref.run).parameters)
    state = cloud(dtype)
    for value in state.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    with np.errstate(all='raise'):
        verify(state)


@pytest.mark.parametrize('axes', [1, 2, 3])
def test_seams(dtype, axes):
    state = cloud(dtype)
    state['pos'][0, 0] = .125
    state['target_pos'][0, :2] = .125
    state['target_pos'][0, 0, :axes] = state['box_size'][:axes] - .125
    result = verify(state)
    np.testing.assert_array_equal(result['displacement'][0, 0, 0, :axes], .25)
    np.testing.assert_array_equal(result['neighbor_displacement'][0, 0, 1, :axes], -.25)


def test_half_period_many_images(dtype):
    state = cloud(dtype)
    state['box_size'][:] = [2, 4, 6]
    state['smoothing_length'] = dtype(5)
    state['pos'][0, :2] = [[0, 0, 0], [1, 2, 3]]
    state['target_pos'][0, :2] = [[1, 2, 3], [0, 0, 0]]
    result = verify(state)
    np.testing.assert_array_equal(result['displacement'][0, 0, 0], [-1, -2, -3])
    np.testing.assert_array_equal(result['displacement'][0, 1, 1], [1, 2, 3])
    np.testing.assert_array_equal(result['neighbor_displacement'][0, 0, 1], [1, 2, 3])


@pytest.mark.parametrize('periods', [1, -3])
def test_translate(dtype, periods):
    state = cloud(dtype)
    state['origin'][:] = [-2, -3, -4]
    before = verify(state)
    state['pos'][:, 0] += periods * state['box_size']
    state['target_pos'][:, 1] -= periods * state['box_size']
    after = verify(state)
    for name in before:
        np.testing.assert_array_equal(after[name], before[name])


def test_reorder_coincident_sources(dtype):
    state = cloud(dtype)
    state['pos'][0, 2] = state['pos'][0, 0]
    before = verify(state)
    order = [2, 3, 1, 0]
    for name in ('pos', 'vel', 'mass', 'valid', 'particle_id'):
        state[name] = state[name][:, order]
    after = verify(state)
    for name, expected in before.items():
        if name in ('source_id', 'source_weight', 'displacement', 'source_covered', 'unallocated'):
            expected = expected[:, order]
        np.testing.assert_array_equal(after[name], expected)


def test_full_cloud_equal_split(dtype):
    state = cloud(dtype)
    state['valid'][:] = state['target_valid'][:] = True
    state['pos'][:] = [4, 6, 8]
    state['target_pos'][:] = [0, 0, 0]
    state['particle_id'][0, 3] = 0
    state['mass'][0, 3] = 10
    state['vel'][:] = [1, -2, 3]
    result = verify(state)
    np.testing.assert_array_equal(result['mass'], 4)
    np.testing.assert_array_equal(result['neighbor_valid'], True)


@pytest.mark.parametrize('mode', ['empty_source', 'empty_target', 'masked', 'gap', 'partial'])
def test_coverage(dtype, mode):
    state = cloud(dtype)
    if mode == 'empty_source':
        for name in ('pos', 'vel', 'mass', 'valid', 'particle_id'):
            state[name] = state[name][:, :0]
    elif mode == 'empty_target':
        for name in ('target_pos', 'target_valid'):
            state[name] = state[name][:, :0]
    elif mode == 'masked':
        state['target_valid'][:] = False
    elif mode == 'gap':
        state['target_pos'][:] = [1, 3, 4]
    result = verify(state)
    assert result['committed'][0] == (mode == 'partial')


def test_mixed_batch(dtype):
    state = cloud(dtype, 129)
    state['periodic'][1] = False
    state['mass'] *= np.arange(1, 130, dtype=dtype)[:, None]
    state['valid'][1::5] = False
    state['target_valid'][2::5] = False
    state['pos'][3::5, 0, 1] += 6
    state['target_pos'][4::5, 0, 2] -= 24
    state['target_pos'][128, 2] = [2, 2, 2]
    verify(state)


def test_strict_support(dtype):
    state = cloud(dtype, 129)
    state['target_pos'][128, 2] = [1.125, 0, 0]
    state['pos'][128, 2] = [1.125, 0, 0]
    state['target_pos'][128, 4] = [.125, 0, 0]
    result = verify(state)
    assert result['source_id'][128, 0, 2] == -1
    assert not result['neighbor_valid'][128, 2, 4]


@pytest.mark.parametrize('field', ['mass', 'particle_id', 'box_size', 'smoothing_length'])
def test_invalid_inputs(dtype, field):
    state = cloud(dtype)
    if field == 'particle_id':
        state[field][0, 1] = state[field][0, 0]
    elif field == 'smoothing_length':
        state[field] = dtype(np.inf)
    else:
        state[field].flat[0] = 0
    with pytest.raises(ValueError, match=field):
        numpy_ref.run(**state)


EPS = 16 * np.finfo(np.float32).eps
CASES = ('face', 'edge', 'corner', 'half', 'coincident', 'translated', 'mixed_axes', 'nonperiodic', 'upper',
         'empty_source', 'empty_target', 'masked', 'gap', 'partial', 'full', 'tail', 'cutoff', 'replay', 'order')


def scene(case):
    count = 129 if case in ('tail', 'cutoff') else 7 if case in ('mixed_axes', 'replay', 'order') else 1

    def batch(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype), count, axis=0)

    state = dict(pos=batch([[.125, .125, .125], [3.875, .25, 0], [2, 2, 2], [np.nan] * 3]),
                 vel=batch([[1, -2, 4], [-3, 1, 2], [2, 0, -1], [np.inf] * 3]),
                 mass=batch([2, 3, 5, np.nan]), valid=batch([1, 1, 1, 0], bool),
                 particle_id=batch([2**62 + 7, 2**32 - 1, 17, -1], np.int64),
                 target_pos=batch([[3.75, 0, 0], [.25, .125, 0], [1.5, 0, 0], [np.nan] * 3, [4, 0, 0]]),
                 target_valid=batch([1, 1, 1, 0, 1], bool), origin=np.zeros(3, np.float32),
                 box_size=np.array([4, 6, 8], np.float32), periodic=np.ones(3, bool), smoothing_length=np.float32(1))
    pos, target = state['pos'], state['target_pos']
    if case in ('face', 'edge', 'corner'):
        axes = CASES.index(case) + 1
        target[:, :2] = .125
        target[:, 0, :axes] = state['box_size'][:axes] - .125
    elif case == 'half':
        state['box_size'][:] = [2, 4, 6]
        state['smoothing_length'] = np.float32(5)
        pos[:, :2] = [[0, 0, 0], [1, 2, 3]]
        target[:, :2] = [[1, 2, 3], [0, 0, 0]]
    elif case in ('coincident', 'order'):
        pos[:, :3] = 0
        if case == 'order':
            state['mass'][:, :3] = 1
            state['vel'][:, :3, 0] = [1, -2**26, 2**26]
            state['target_valid'][:, :4] = False
            for name in BINDING.reads[:5]:
                state[name][1::2] = state[name][1::2, ::-1]
    elif case == 'translated':
        state['origin'][:] = [-2, -3, -4]
        pos[:, 0] -= 3 * state['box_size']
        target[:, 1] += 2 * state['box_size']
    elif case == 'mixed_axes':
        state['periodic'][1] = False
        pos[1::2, 0, 1] += 6
        target[2::3, 2] = [2, 2, -6]
    elif case == 'nonperiodic':
        state['periodic'][:] = False
    elif case == 'upper':
        state['origin'][:] = [-.1, .05, .01]
        state['box_size'][:] = [3.9, 2.8, 4.8]
        pos[:, 0] = target[:, 1] = state['origin'] + state['box_size']
    elif case in ('empty_source', 'empty_target'):
        for name in BINDING.reads[:5] if case == 'empty_source' else BINDING.reads[5:7]:
            state[name] = state[name][:, :0]
    elif case == 'masked':
        state['target_valid'][:] = False
    elif case == 'gap':
        target[:] = [1, 3, 4]
    elif case == 'full':
        state['valid'][:] = state['target_valid'][:] = True
        state['particle_id'][:, 3] = 0
        state['mass'][:, 3] = 10
        state['vel'][:] = [1, -2, 3]
        pos[:] = state['box_size']
        target[:] = 0
    elif case == 'tail':
        state['mass'] *= np.arange(1, count + 1, dtype=np.float32)[:, None]
        state['valid'][1::5] = False
        state['target_valid'][2::5] = False
        target[128, 2] = pos[128, 2]
        state['particle_id'][128, 2] = 2**63 - 1
    elif case == 'cutoff':
        target[-1, 2] = pos[-1, 2] = [1.125, .125, .125]
        target[-1, 4] = pos[-1, 0]
    return state


def thresholds(state, reference):
    size = state['box_size']
    periodic = state['periodic']
    radius2 = float(state['smoothing_length']) ** 2
    target = state['target_pos']
    distances = []
    for points, first, second in ((state['pos'], state['valid'], state['target_valid']),
                                  (target, reference['valid'], reference['valid'])):
        delta = points[:, :, None].astype(float) - target[:, None, :]
        delta = delta[first[:, :, None] & second[:, None, :]]
        delta[:, periodic] -= size[periodic] * np.rint(delta[:, periodic] / size[periodic])
        distances.extend(np.sum(delta * delta, axis=-1))
    near = np.count_nonzero(np.abs(np.asarray(distances) - radius2) < EPS * (radius2 + 1))
    assert near <= .01 * len(distances)


def kernel_check(result, state, reference):
    assert tuple(result) == BINDING.writes
    thresholds(state, reference)

    def compare(name, actual, expected, scale=None):
        error = np.abs(actual.astype(float) - expected)
        bound = EPS * (1 + (np.abs(expected.astype(float)) if scale is None else scale))
        ratio = np.max(error / bound, initial=0.)
        assert ratio <= 1, name

    for name, expected in reference.items():
        actual = result[name]
        assert (actual.shape, actual.dtype) == (expected.shape, expected.dtype)
        if expected.dtype == np.float32:
            compare(name, actual, expected)
            zeros = expected == 0
            np.testing.assert_array_equal(actual[zeros].view(np.uint32), expected[zeros].view(np.uint32), err_msg=name)
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=name)
    mass = np.where(state['valid'], state['mass'], 0.)
    momentum = mass[..., None] * np.where(state['valid'][..., None], state['vel'], 0.)
    for name, terms in (('mass', mass), ('momentum', momentum)):
        total = result[name].sum(axis=1, dtype=float) + result['unallocated_' + name]
        compare('total_' + name, total, terms.sum(axis=1, dtype=float), np.abs(terms).sum(axis=1, dtype=float))


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def runner(request, tmp_path_factory):
    from neuron_sim.sph.boundary.sph_periodic_remap import kernel as device

    compiler = compiled.namespace()
    leaves = {}

    def run(state):
        reference = numpy_ref.run(**state)
        with patch.object(numpy_ref, 'run', side_effect=AssertionError), \
                patch.object(numpy_ref, 'sph_periodic_remap', side_effect=AssertionError):
            data = device.pack(**state)
            shape = data.sources, data.targets
            if shape not in leaves:
                leaves[shape] = device.build(*shape)
            leaf = leaves[shape]
            assert device.BINDING is BINDING and leaf.reads == BINDING.reads and leaf.writes == BINDING.writes

            def launch(*args):
                if request.param == 'nki':
                    return leaf.simulate_batch(*args)
                folder = tmp_path_factory.mktemp('remap')
                neff, outputs = compiler['compile_trn2'](leaf.function, *args, artifacts_dir=str(folder),
                                                          simulate_compiled=True)
                size = Path(neff).stat().st_size
                assert size > 0
                return outputs

            result = device.execute(leaf, data, launch)
        kernel_check(result, state, reference)
        return result

    return run


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_remap(runner, case):
    state = scene(case)
    result = runner(state)
    if case == 'half':
        np.testing.assert_array_equal(result['displacement'][0, 0, 0], [-1, -2, -3])
        np.testing.assert_array_equal(result['neighbor_displacement'][0, 0, 1], [1, 2, 3])
        assert (result['source_id'][0, :, 0] >= 0).sum() == 3
    elif case == 'order':
        np.testing.assert_array_equal(result['momentum'][:, 4, 0], 1)
    elif case == 'tail':
        assert result['source_id'][128, 2, 2] == 2**63 - 1
        assert result['mass'][128, 2] == 645 and result['mass'][0, 2] == 0
    elif case == 'cutoff':
        assert result['source_id'][-1, 0, 2] == -1 and not result['neighbor_valid'][-1, 2, 4]
    elif case == 'replay':
        assert result['neighbor_valid'][:, 0, 1].all()
        state['valid'][:, :2] = False
        state['pos'][:, 2] = [1, 1, 1]
        state['target_pos'][:, 2] = [1, 1, 1]
        state['periodic'][:] = False
        state['smoothing_length'] = np.float32(.5)
        second = runner(state)
        assert (second['source_id'][:, :2] == -1).all()
        assert not second['neighbor_valid'][:, 0].any()
        assert second['neighbor_valid'][:, 2, 2].all()
