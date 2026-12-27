"""Independent slot-pair graph and scalar distance replay.

Exercise the same raw dynamic graphs at both NKI validation levels.
"""

import math
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.pbd.scheduling.pbd_dynamic_coloring import reference as coloring
from neuron_sim.pbd.scheduling.pbd_dynamic_coloring.reference import pbd_dynamic_coloring
from neuron_sim.pbd.scheduling.pbd_dynamic_topology.reference import EdgeHistory
from tests.support import compiled


def _case(pairs, budget=2, rounds=3, dtype=np.float64, batch=1):
    rng = np.random.default_rng(45)
    vectors = (batch, 7, 3)
    shape = (batch, len(pairs))
    return dict(timestep=dtype(0.25), position=rng.uniform(-1, 1, vectors).astype(dtype),
                velocity=rng.uniform(-0.3, 0.3, vectors).astype(dtype),
                acceleration=rng.uniform(-0.2, 0.2, vectors).astype(dtype),
                inv_mass=np.tile(np.array([1, 2, 1, 0.5, 1, 2, 1], dtype), (batch, 1)),
                rest_length=rng.uniform(0.5, 1.25, shape).astype(dtype),
                compliance=rng.uniform(0.01, 0.1, shape).astype(dtype),
                endpoints=np.tile(np.array(pairs, int).reshape(-1, 2), (batch, 1, 1)),
                edge_id=np.array([rng.permutation(len(pairs)) * 11 for _ in range(batch)]),
                valid=np.ones(vectors[:2], bool), constraint_valid=np.ones(shape, bool),
                iterations=rounds, color_budget=budget)


def _graph(data, env):
    ids = data['edge_id'][env]
    pairs = data['endpoints'][env]
    slots = [slot for slot in np.flatnonzero(data['constraint_valid'][env]) if data['valid'][env, pairs[slot]].all()]
    graph = np.zeros((len(ids), len(ids)), bool)
    for first, second in combinations(range(len(slots)), 2):
        common = set(pairs[slots[first]]).intersection(pairs[slots[second]])
        if any(data['inv_mass'][env, node] > 0 for node in common):
            graph[first, second] = graph[second, first] = True
    colors = np.full(len(ids), -1)
    budget = data['color_budget']
    serial = iter(range(budget, budget + len(slots)))
    for edge in sorted(range(len(slots)), key=lambda index: ids[slots[index]]):
        for color in range(budget):
            if not np.any(graph[edge] & (colors == color)):
                colors[edge] = color
                break
        else:
            colors[edge] = next(serial)
    return slots, graph, colors


def _replay(data, env, prior, result):
    slots, graph, colors = _graph(data, env)
    size = len(slots)
    assert result.count[env] == size
    np.testing.assert_array_equal(result.source_slot[env], slots + [-1] * (len(colors) - size))
    np.testing.assert_array_equal(result.conflicts[env], graph)
    np.testing.assert_array_equal(result.colors[env], colors)
    np.testing.assert_array_equal(result.overflow[env], colors >= data['color_budget'])
    assert not np.any(graph & (result.colors[env, :, None] == result.colors[env]))
    ids = data['edge_id'][env, slots]
    pairs = data['endpoints'][env, slots]
    np.testing.assert_array_equal(result.history.edge_id[env, :size], ids)
    np.testing.assert_array_equal(result.history.endpoints[env, :size], pairs)
    np.testing.assert_array_equal(result.history.edge_id[env, size:], -1)
    np.testing.assert_array_equal(result.history.endpoints[env, size:], -1)
    keys = [(identity, *pair) for identity, pair in zip(ids, pairs, strict=True)]
    initial = [prior.get(key, 0.) for key in keys] + [0.] * (len(colors) - size)
    np.testing.assert_array_equal(result.migrated[env], initial)
    total = np.array(initial, dtype=float)
    terms = abs(total)
    dt = float(data['timestep'])
    start = data['position'][env].astype(float)
    mass = data['inv_mass'][env].astype(float)
    valid = data['valid'][env]
    moving = valid & (mass > 0)
    predicted = np.where(valid[:, None], start, 0.)
    speed = data['velocity'][env].astype(float) + dt * data['acceleration'][env].astype(float)
    predicted[moving] += speed[moving] * dt
    points = predicted.copy()
    for _ in range(data['iterations']):
        for edge in sorted(range(size), key=lambda index: (colors[index], ids[index])):
            left, right = pairs[edge]
            distance = math.dist(points[left], points[right])
            if not distance or not (mass[left] or mass[right]):
                continue
            slot = slots[edge]
            alpha = float(data['compliance'][env, slot]) / dt**2
            error = float(data['rest_length'][env, slot]) - distance - alpha * total[edge]
            step = error / (mass[left] + mass[right] + alpha)
            total[edge] += step
            terms[edge] += abs(step)
            for axis in range(3):
                shift = (points[left, axis] - points[right, axis]) * step / distance
                points[left, axis] += mass[left] * shift
                points[right, axis] -= mass[right] * shift
    velocity = np.where(moving[:, None], (points - start) / dt, 0.)
    np.testing.assert_array_equal(result.position[env, ~moving], predicted[~moving])
    np.testing.assert_array_equal(result.velocity[env, ~moving], 0.)
    np.testing.assert_array_equal(result.history.multiplier[env, size:], 0.)
    dtype = data['position'].dtype
    ratios = []
    for actual, expected, scale in (
        (result.predicted_position, predicted, abs(predicted) + 1),
        (result.position, points, abs(points) + 1),
        (result.velocity, velocity, (abs(points) + abs(start)) / dt + 1),
        (result.history.multiplier, total, max(1, data['iterations']) * (terms + 1)),
    ):
        assert actual.dtype == dtype
        ratio = abs(actual[env].astype(float) - expected) / (16 * np.finfo(dtype).eps * scale)
        ratios.append(ratio.max(initial=0))
        assert ratios[-1] <= 1
    return dict(zip(keys, result.history.multiplier[env, :size], strict=True)), ratios


def _reference_check(data, prior=None):
    result = coloring.pbd_dynamic_coloring(**data)
    histories, ratios = [], []
    for env in range(len(data['position'])):
        history, errors = _replay(data, env, {} if prior is None else prior[env], result)
        histories.append(history)
        ratios.append(errors)
    return result, histories


STAR = [(0, node) for node in range(1, 7)]
CHAIN = [(node, node + 1) for node in range(6)]


@pytest.mark.parametrize('pairs', [STAR, CHAIN, CHAIN + [(6, 0)], [(0, 1), (2, 3), (3, 4)], []])
@pytest.mark.parametrize('budget', [0, 2, 8])
def test_graph_and_replay(pairs, budget):
    _reference_check(_case(pairs, budget))


@pytest.mark.parametrize('dtype,batch', [(np.float64, 7), (np.float32, 129)])
def test_frames(dtype, batch):
    data = _case(CHAIN + [(6, 0), (0, 3)], dtype=dtype, batch=batch)
    data['inv_mass'][::2, 0] = 0
    data['valid'][1::3, 6] = False
    data['constraint_valid'][::3, 2] = False
    data['compliance'][:, 1] = 0
    first, prior = _reference_check(data)
    for name in ('endpoints', 'edge_id', 'constraint_valid', 'rest_length', 'compliance'):
        data[name] = data[name][:, ::-1].copy()
    reordered, _ = _reference_check(data)
    np.testing.assert_array_equal(first.position, reordered.position)
    data.update(position=first.position, velocity=first.velocity, previous=first.history)
    data['constraint_valid'][:, 5] = True
    data['constraint_valid'][:, 3] = False
    data['edge_id'][:, 1] = 1001
    data['endpoints'][:, 0] = (2, 5)
    data['inv_mass'][:, 0] = 1
    second, prior = _reference_check(data, prior)
    data.update(position=second.position, velocity=second.velocity, previous=second.history)
    data['constraint_valid'][:, 3] = True
    _reference_check(data, prior)


def test_fixed_hub_and_degenerate_edges():
    data = _case(STAR, budget=1)
    data['inv_mass'][0, :2] = 0
    data['position'][0, 2] = data['position'][0, 0]
    data['velocity'].fill(0)
    data['acceleration'].fill(0)
    result, _ = _reference_check(data)
    np.testing.assert_array_equal(result.colors, 0)
    np.testing.assert_array_equal(result.history.multiplier[0, :2], 0.)
    np.testing.assert_array_equal(result.position[0, :3], data['position'][0, :3])


def test_zero_rounds_and_padding():
    data = _case(CHAIN, rounds=0)
    data['constraint_valid'][0, 1] = False
    data['endpoints'][0, 1] = -99
    data['rest_length'][0, 1] = np.nan
    result, _ = _reference_check(data)
    np.testing.assert_array_equal(result.position, result.predicted_position)
    np.testing.assert_array_equal(result.history.multiplier, 0.)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_serial_spill_each_round(dtype):
    data = _case([(1, 2), (0, 1)], budget=1, rounds=2, dtype=dtype)
    data['edge_id'][0] = [50, 10]
    data['position'].fill(0)
    data['position'][0, :3, 0] = [0, 2, 4]
    data['velocity'].fill(0)
    data['acceleration'].fill(0)
    data['inv_mass'].fill(1)
    data['compliance'].fill(0)
    data['rest_length'].fill(1)
    result, _ = _reference_check(data)
    np.testing.assert_array_equal(result.colors, [[1, 0]])
    np.testing.assert_array_equal(result.position[0, :3, 0], [0.875, 2.0625, 3.0625])
    np.testing.assert_array_equal(result.history.multiplier, [[-0.9375, -0.875]])


def test_detect_corrupt_color_before_projection(monkeypatch):
    original = coloring._color

    def corrupt(*args):
        graph, colors = original(*args)
        colors[0, 1] = colors[0, 0]
        return graph, colors

    monkeypatch.setattr(coloring, '_color', corrupt)
    with pytest.raises(ValueError, match='conflicting writable'):
        coloring.pbd_dynamic_coloring(**_case(CHAIN, rounds=0))


@pytest.mark.parametrize('budget', [-1, True, 1.5])
def test_bad_budget(budget):
    with pytest.raises(ValueError, match='budget'):
        coloring.pbd_dynamic_coloring(**_case(STAR, budget))


def test_duplicate_identity():
    data = _case(CHAIN)
    data['edge_id'].fill(0)
    with pytest.raises(ValueError, match='duplicate'):
        coloring.pbd_dynamic_coloring(**data)


CASES = [
    ('rewire', 7, 2, 2), ('star', 1, 2, 1), ('empty', 7, 1, 0), ('fixed', 7, 2, 1),
    ('serial', 7, 3, 0), ('mixed', 129, 2, 2), ('degenerate', 1, 2, 4), ('zero_rounds', 7, 0, 3),
    ('no_slots', 1, 2, 1),
]


def _inputs(case, env, rounds, budget):
    rng = np.random.default_rng(145)
    position, velocity, acceleration = rng.standard_normal((3, env, 5, 3), dtype=np.float32)
    mass = rng.choice(np.array([.5, 1., 2.], np.float32), (env, 5))
    valid = np.ones(mass.shape, bool)
    enabled = np.ones((env, 4), bool)
    rest = rng.uniform(.25, 1.5, enabled.shape).astype(np.float32)
    compliance = rng.choice(np.array([0., .03125, .125], np.float32), enabled.shape)
    pairs = np.tile(np.array([[0, 1], [1, 2], [2, 3], [3, 4]], np.int32), (env, 1, 1))
    ids = np.tile(np.array([16777217, 9, 16777216, 2], np.int32), (env, 1))
    previous = None
    if case in ('star', 'fixed'):
        pairs[:, :, 0] = 0
        if case == 'fixed':
            mass[:, 0] = 0
            mass[::2, 2] = 0
    elif case == 'no_slots':
        pairs, ids, enabled, rest, compliance = (array[:, :0] for array in (pairs, ids, enabled, rest, compliance))
    elif case == 'empty':
        enabled[:] = False
        pairs[:] = -1
        rest[:] = np.nan
    elif case == 'degenerate':
        position[:, 1] = position[:, 0]
        velocity[:] = acceleration[:] = 0
        mass[:, 3:] = 0
    elif case in ('rewire', 'mixed', 'zero_rounds'):
        previous = EdgeHistory(ids[:, ::-1].copy(), pairs[:, ::-1].copy(),
                               rng.uniform(-.5, .5, ids.shape).astype(np.float32))
        pairs[::2, 2] = (0, 3)
        ids[1::3, 1] = 22
        enabled[::3, 1] = False
        valid[2::4, 4] = False
        position[~valid] = np.nan
        mass[1::4, 1] = 0
        for row in range(env):
            order = rng.permutation(4)
            for array in (pairs, ids, enabled, rest, compliance):
                array[row] = array[row, order]
    return (.5, position, velocity, acceleration, mass, rest, compliance, pairs, ids, valid, enabled,
            rounds, budget, previous)


def _kernel_check(inputs, got):
    from neuron_sim.pbd.scheduling.pbd_dynamic_coloring import kernel

    ref = pbd_dynamic_coloring(*inputs)
    expected = (ref.count, ref.source_slot, ref.conflicts, ref.colors, ref.overflow, ref.migrated,
                *ref.history, ref.predicted_position, ref.position, ref.velocity)
    mass, pairs, valid, enabled = inputs[4], inputs[7], inputs[9], inputs[10]
    for row, colors in enumerate(got.colors):
        active = [slot for slot in np.flatnonzero(enabled[row]) if valid[row, pairs[row, slot]].all()]
        np.testing.assert_array_equal(got.source_slot[row, colors >= 0], active)
        writers = set()
        for slot, color in zip(active, colors[:len(active)], strict=True):
            for node in pairs[row, slot]:
                if mass[row, node] > 0:
                    assert (node, color) not in writers
                    writers.add((node, color))
    for name, target in zip(kernel.BINDING.writes, expected, strict=True):
        actual = getattr(got, name)
        if target.dtype != np.float32 or name == 'migrated':
            np.testing.assert_array_equal(actual, target, err_msg=name)
            continue
        assert actual.dtype == np.float32
        if name in ('position', 'velocity', 'predicted_position'):
            fixed = ~valid | (mass == 0)
            np.testing.assert_array_equal(actual[fixed], target[fixed])
        if name == 'multiplier':
            unchanged = ref.history.multiplier == ref.migrated
            np.testing.assert_array_equal(actual[unchanged], target[unchanged])
        np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(target))
        finite = np.isfinite(target)
        np.testing.assert_array_equal(actual[~finite], target[~finite])
        values = target[finite].astype(np.float64)
        ratio = np.abs(actual[finite] - values) / ((1 + np.abs(values)) * 16 * np.finfo(np.float32).eps)
        assert np.all(ratio <= 1), name


@pytest.mark.simulator
@pytest.mark.parametrize('case,env,rounds,budget', CASES)
def test_nki(case, env, rounds, budget):
    from neuron_sim.runtime import executor

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.pbd.scheduling.pbd_dynamic_coloring import kernel

    inputs = _inputs(case, env, rounds, budget)
    model, frame = kernel.bind(*inputs)
    with patch.object(executor, 'launch', wraps=executor.launch) as launched:
        got, info = _conv.run_segment(model, frame, kernel.BINDING.segment)
    assert launched.call_count == (env + 127) // 128
    assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('pbd_dynamic_coloring', 'kernel')
    assert info['instructions']['DMA'] > 0
    _kernel_check(inputs, got)


@pytest.mark.compiled
@pytest.mark.parametrize('case,env,rounds,budget', CASES)
def test_trn2(case, env, rounds, budget, tmp_path, monkeypatch):
    from neuron_sim.pbd.scheduling.pbd_dynamic_coloring import kernel

    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    tools = compiled.namespace()
    inputs = _inputs(case, env, rounds, budget)
    model, frame = kernel.bind(*inputs)
    leaf = kernel.build(model)
    batches = []
    for number, args in enumerate(leaf.batches(frame)):
        folder = tmp_path / str(number)
        folder.mkdir()
        neff, outputs = tools['compile_trn2'](leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0 and outputs is not None
        batches.append(outputs)
    assert len(batches) == (env + 127) // 128
    values = {}
    for name, chunks in zip(leaf.output_names, zip(*batches, strict=True), strict=True):
        target = getattr(frame, name)
        assert all(chunk.dtype == target.dtype for chunk in chunks)
        values[name] = np.concatenate(chunks)[:env].reshape(target.shape)
    _kernel_check(inputs, frame.replace(**values))
