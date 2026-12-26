"""Independent graph traversal, scalar moments and hand-computed lineage.

Exercise identical frame streams on NKI and compiler-side trn2 simulation.
"""

from math import fsum
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.core.sph_component_tracking.reference import ComponentHistory, sph_component_tracking
from neuron_sim.sph.core.sph_neighbor_cache.reference import sph_neighbor_cache
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_scene(dtype, ids, masses, edges=(), environments=1):
    shape = environments, len(ids)
    rng = np.random.default_rng(46)
    pair = np.asarray(edges, np.int32).reshape(-1, 2)
    return dict(pos=rng.integers(-32, 33, (*shape, 3)).astype(dtype) / 8,
                vel=rng.integers(-32, 33, (*shape, 3)).astype(dtype) / 4,
                surface_weight=rng.integers(0, 10, shape).astype(dtype) / 8,
                mass=np.broadcast_to(np.asarray(masses, dtype), shape).copy(),
                particle_id=np.broadcast_to(np.asarray(ids, np.int64), shape).copy(),
                valid=np.ones(shape, bool), pair=np.tile(pair, (environments, 1, 1)),
                pair_valid=np.ones((environments, len(pair)), bool))


def traverse(frame, env):
    ids = frame['particle_id'][env]
    graph = {slot: set() for slot in np.flatnonzero(frame['valid'][env])}
    for index, (left, right) in enumerate(frame['pair'][env]):
        if frame['pair_valid'][env, index] and left in graph and right in graph:
            graph[left].add(right)
            graph[right].add(left)
    unseen = set(graph)
    groups = []
    while unseen:
        stack = [unseen.pop()]
        members = []
        while stack:
            slot = stack.pop()
            members.append(slot)
            neighbors = graph[slot] & unseen
            unseen.difference_update(neighbors)
            stack.extend(neighbors)
        groups.append(members)
    return sorted(groups, key=lambda members: min(ids[members]))


def reference_check(frame, expected_ids=None, cursor=None, history=None):
    result = sph_component_tracking(**frame, history=history)
    valid = frame['valid']
    state = result['history']
    mapping = np.full(valid.shape, -1, np.int32)
    labels = np.full(valid.shape, -1, np.int64)
    persistent = labels.copy()
    expected = {name: np.zeros(valid.shape, float) for name in ('mass', 'surface_weight')}
    expected.update({name: np.zeros((*valid.shape, 3), float) for name in ('center', 'momentum')})
    for env in range(len(valid)):
        groups = traverse(frame, env)
        assert result['count'][env] == len(groups)
        labels[env, :len(groups)] = range(len(groups)) if expected_ids is None else expected_ids
        assert state.next_id[env] == (len(groups) if cursor is None else cursor)
        for region, slots in enumerate(groups):
            mapping[env, slots] = region
            persistent[env, slots] = labels[env, region]
            for name in ('mass', 'surface_weight'):
                expected[name][env, region] = sum(float(frame[name][env, slot]) for slot in slots)
            for axis in range(3):
                for name, source in [('center', 'pos'), ('momentum', 'vel')]:
                    moment = fsum(float(frame['mass'][env, slot]) * float(frame[source][env, slot, axis])
                                  for slot in slots)
                    if name == 'center':
                        moment /= expected['mass'][env, region]
                    expected[name][env, region, axis] = moment
    np.testing.assert_array_equal(result['particle_region'], mapping, strict=True)
    np.testing.assert_array_equal(result['component_id'], labels, strict=True)
    np.testing.assert_array_equal(state.component_id, persistent, strict=True)
    np.testing.assert_array_equal(state.particle_id, np.where(valid, frame['particle_id'], -1))
    np.testing.assert_array_equal(state.mass, np.where(valid, frame['mass'], 0), strict=True)
    for name, reference in expected.items():
        actual = result[name]
        assert actual.dtype == frame['pos'].dtype and actual.shape == reference.shape
        np.testing.assert_array_equal(actual[labels < 0], 0)
        if actual.dtype == np.float64:
            np.testing.assert_array_equal(actual, reference)
        else:
            error = np.abs(actual.astype(float) - reference)
            ratio = np.max(error / (16 * np.finfo(np.float32).eps * (np.abs(reference) + 1)), initial=0)
            assert ratio <= 1
    return state


def test_isolated_and_masked_bridge(dtype):
    frame = reference_scene(dtype, [90, 11, 70, 11, 4], [2, 1, 3, np.nan, 5],
                            [(0, 1), (1, 2), (2, 3), (3, 4), (-1, 99), (1, 0), (4, 4)])
    frame['pair_valid'][0, [1, 4]] = False
    frame['valid'][0, 3] = False
    frame['pos'][0, 3] = np.nan
    frame['surface_weight'] = np.array([[True, False, True, True, False]])
    reference_check(frame)


def test_reference_long_chain(dtype):
    size = 2049
    edges = [(slot + 1, slot) for slot in range(size - 1)]
    reference_check(reference_scene(dtype, np.arange(size)[::-1], np.arange(size) % 5 + 1, edges[::2] + edges[1::2]))


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_environment_isolation(dtype, environments):
    rng = np.random.default_rng(92)
    size = 17
    frame = reference_scene(dtype, np.arange(size) + 2**40, 1, [(0, 0)] * 24, environments)
    frame['pair'][:] = rng.integers(size, size=frame['pair'].shape)
    frame['pair_valid'][:] = rng.random((environments, 24)) < 0.65
    frame['valid'][:] = rng.random((environments, size)) < 0.8
    frame['mass'][:] = rng.integers(1, 20, (environments, size)) / 4
    state = reference_check(frame)
    frame['pair'] = frame['pair'][:, ::-1, ::-1]
    frame['pair_valid'] = frame['pair_valid'][:, ::-1]
    reference_check(frame, history=state)


def test_three_frames_break_and_merge(dtype):
    frame = reference_scene(dtype, [4, 5, 6, 7], [1, 1, 3, 2])
    frame['pos'][:] = 0
    cache = history = None
    for gap, ids, cursor in [(0.875, [0], 1), (1.125, [1, 0], 2), (0.875, [0], 2)]:
        frame['pos'][0, :, 0] = [0, 0.75, 0.75 + gap, 1.5 + gap]
        neighbors = sph_neighbor_cache(frame['pos'], frame['mass'], frame['valid'], frame['particle_id'],
                                       1, 0.5, cache)
        assert neighbors['rebuild'][0] == (cache is None)
        cache = neighbors['cache']
        frame.update(pair=neighbors['pair'], pair_valid=neighbors['pair_valid'])
        history = reference_check(frame, ids, cursor, history)


def test_ties_reorder_and_retirement(dtype):
    frame = reference_scene(dtype, [30, 10, 20], [2, 1, 1], [(0, 1), (1, 2)])
    first = reference_check(frame)
    frame['mass'][:] = 99
    frame['particle_id'][:] = 0
    split = reference_scene(dtype, [20, 30, 10], [1, 2, 1], [(2, 0)])
    second = reference_check(split, [0, 1], 2, first)
    merged = reference_scene(dtype, [30, 20, 10], [2, 1, 1], [(0, 1), (0, 2)])
    third = reference_check(merged, [0], 2, second)
    reference_check(split, [0, 2], 3, third)
    reference_check(split, [0, 1], 2, first)


def test_overlap_clipped_by_both_frames(dtype):
    old = reference_scene(dtype, [1, 2, 3, 4], [20, 1, 3, 2], [(0, 1), (2, 3)])
    state = reference_check(old)
    current = reference_scene(dtype, [1, 2, 3, 4, 5], [1, 20, 3, 2, 100], [(0, 1), (1, 2), (2, 3), (3, 4)])
    reference_check(current, [1], 2, state)


def test_competing_claims_fall_back(dtype):
    old = reference_scene(dtype, [10, 20, 30, 40], [5, 6, 3, 4], [(0, 1), (2, 3)])
    state = reference_check(old)
    now = reference_scene(dtype, [40, 30, 20, 10], [4, 3, 6, 5], [(3, 1), (2, 0)])
    reference_check(now, [1, 0], 2, state)


def test_reorder_keeps_identity_and_reduction_order(dtype):
    frame = reference_scene(dtype, [8, 5, 7, 2], [1, 1, 1, 1], [(0, 2), (2, 3)])
    large = 2 ** (np.finfo(dtype).nmant + 2)
    frame['vel'][0, :, 0] = [1, 0, -large, large]
    state = reference_check(frame)
    order = [1, 3, 0, 2]
    for name in ('particle_id', 'pos', 'vel', 'surface_weight', 'valid', 'mass'):
        frame[name] = frame[name][:, order]
    frame['pair'] = np.argsort(order)[frame['pair']]
    reference_check(frame, [0, 1], 2, state)


def test_empty_frame_and_birth(dtype):
    first = reference_check(reference_scene(dtype, [7, 2], [3, 4]))
    empty = reference_check(reference_scene(dtype, [], []), [], 2, first)
    reference_check(reference_scene(dtype, [70, 9], [3, 4]), [2, 3], 4, empty)
    reference_check(reference_scene(dtype, [6, 7], [3, 4]), [2, 1], 3, first)


def test_duplicate_identity(dtype):
    frame = reference_scene(dtype, [5, 5], [2, 3])
    with pytest.raises(ValueError, match='unique'):
        sph_component_tracking(**frame)
    frame['particle_id'][0, 1] = 7
    state = reference_check(frame)
    state.particle_id[0, 1] = 5
    with pytest.raises(ValueError, match='duplicate'):
        sph_component_tracking(**frame, history=state)


def test_active_pair_out_of_range(dtype):
    with pytest.raises(ValueError, match='outside'):
        sph_component_tracking(**reference_scene(dtype, [1], [2], [(-1, 0)]))


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core.sph_component_tracking import kernel
    from tests.support import kernel_contract_checks as _testing

    if request.param == 'nki':
        def simulate(frame, history):
            with _testing.simulator_only():
                return kernel.run(**frame, history=history)
        return simulate
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled.fresh()

    def launch(leaf, *args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        counts = compiler.instruction_counts(folder)
        assert counts['TENSOR_TENSOR'] > 0
        return outputs

    return lambda frame, history: kernel.run(**frame, history=history, launch=launch)


def scene(ids, masses, edges=(), nenv=1):
    rng = np.random.default_rng(146)
    shape = (nenv, len(ids))
    pair = np.asarray(edges, np.int32).reshape(-1, 2)
    return dict(pos=rng.normal(size=(*shape, 3)).astype(np.float32),
                vel=rng.normal(size=(*shape, 3)).astype(np.float32),
                mass=np.tile(np.asarray(masses, np.float32), (nenv, 1)),
                surface_weight=rng.random(shape, dtype=np.float32),
                particle_id=np.tile(np.asarray(ids, np.int64), (nenv, 1)), valid=np.ones(shape, bool),
                pair=np.tile(pair, (nenv, 1, 1)), pair_valid=np.ones((nenv, len(pair)), bool))


def check(execute, *frames, initial=None):
    expected_history = actual_history = initial
    worst = 0.
    for frame in frames:
        expected = sph_component_tracking(**frame, history=expected_history)
        actual = execute(frame, actual_history)
        expected_history, actual_history = expected['history'], actual['history']
        for name in ('count', 'particle_region', 'component_id'):
            np.testing.assert_array_equal(actual[name], expected[name], strict=True, err_msg=name)
        for name in expected_history._fields:
            np.testing.assert_array_equal(getattr(actual_history, name), getattr(expected_history, name),
                                          strict=True, err_msg=name)
        for name in ('mass', 'center', 'momentum', 'surface_weight'):
            reference = expected[name].astype(np.float64)
            assert actual[name].shape == reference.shape and actual[name].dtype == np.float32
            np.testing.assert_array_equal(actual[name][reference == 0], 0.)
            ratio = np.abs(actual[name] - reference) / ((np.abs(reference) + 1) * 16 * np.finfo(np.float32).eps)
            assert ratio.max(initial=0) <= 1, (name, ratio.max())
            worst = max(worst, ratio.max(initial=0))
    return actual_history


def test_kernel_long_chain(execute):
    size = 41
    frame = scene(range(size), np.linspace(.25, 4, size), [(slot + 1, slot) for slot in reversed(range(size - 1))])
    state = check(execute, frame)
    np.testing.assert_array_equal(state.component_id, 0)


def test_bridge_split_reconnect(execute):
    edges = [(0, 1), (1, 2), (2, 3)]
    joined = scene([4, 5, 6, 7], [1, 1, 3, 2], edges)
    split = scene([4, 5, 6, 7], [1, 1, 3, 2], edges)
    split['pair_valid'][0, 1] = False
    state = check(execute, joined, split, joined)
    assert state.next_id[0] == 2


def test_tied_split_and_merge(execute):
    first = scene([30, 10, 20], [2, 1, 1], [(0, 1), (1, 2)])
    split = scene([20, 30, 10], [1, 2, 1], [(2, 0)])
    merged = scene([30, 20, 10], [2, 1, 1], [(0, 1), (0, 2)])
    check(execute, first, split, merged, split)


def test_conflict_fallback(execute):
    old = scene([10, 20, 30, 40], [5, 6, 3, 4], [(0, 1), (2, 3)])
    now = scene([40, 30, 20, 10], [4, 3, 6, 5], [(3, 1), (2, 0)])
    check(execute, old, now)


def test_overlap_mass_and_growth(execute):
    old = scene([1, 2, 3, 4], [20, 1, 3, 2], [(0, 1), (2, 3)])
    now = scene([1, 2, 3, 4, 5], [1, 20, 3, 2, 100], [(0, 1), (1, 2), (2, 3), (3, 4)])
    check(execute, old, now)


def test_permutation_and_cancellation(execute):
    frame = scene([8, 5, 7, 2], [1]*4, [(0, 2), (2, 3)])
    frame['vel'][0, :, 0] = [1, 0, -(2**25), 2**25]
    order = [1, 3, 0, 2]
    moved = {key: value[:, order] for key, value in frame.items() if not key.startswith('pair')}
    moved.update(pair=np.argsort(order)[frame['pair']], pair_valid=frame['pair_valid'])
    check(execute, frame, moved)


def test_empty_retirement(execute):
    check(execute, scene([7, 2], [3, 4]), scene([], []), scene([7], [3]))


def test_inactive_and_duplicate_edges(execute):
    frame = scene([50, 20, 30, 40, -1], [3, 1, 5, 2, 0], [(0, 1), (1, 0), (1, 4), (4, 2), (3, 3), (-1, 99)], 7)
    frame['valid'][:, 4] = False
    frame['valid'][1] = False
    frame['pair_valid'][:, -1] = False
    for key in ('pos', 'vel', 'mass', 'surface_weight'):
        frame[key][~frame['valid']] = np.nan
    check(execute, frame)


def test_tail_and_relabel(execute):
    frame = scene([8, 3, 7, 5, 1, 6], [1, 2, 3, 4, 5, 6], [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)], 129)
    rng = np.random.default_rng(9146)
    frame['pair'][:] = rng.integers(0, 6, frame['pair'].shape)
    frame['pair_valid'][:] = rng.random((129, 5)) > .25
    frame['valid'][:] = rng.random((129, 6)) > .15
    frame['valid'][0] = False
    frame['valid'][-1] = True
    frame['mass'] *= rng.uniform(.1, 2, (129, 6)).astype(np.float32)
    next_frame = dict(frame, pair_valid=~frame['pair_valid'], valid=np.ones((129, 6), bool))
    check(execute, frame, next_frame)


def test_exact_ids_and_carry(execute):
    base = 2**60
    cursor = base + 2**32 - 1
    history = ComponentHistory(np.array([[base + 3, base + 2]]), np.ones((1, 2), np.float32),
                               np.array([[base + 1, base]]), np.array([cursor]))
    frame = scene([base + 3, base + 2, 1, base + 1], [2, 1, 4, 3], [(0, 1)])
    check(execute, frame, initial=history)
