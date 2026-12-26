"""Restart through the formal cable binding and continue the actual advance."""

import math

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cable.core import cable_restart as restart
from neuron_sim.cable.core import cable_step_state as step
from neuron_sim.cable.core.cable_batch_state import reference as batch

MODEL = step.Dimensions(1, 2)
KEY = 2**55 + 31


def chain(count=1, dtype=np.float32, offset=0):
    state = batch.empty(count, 1, 2, dtype)
    state.cable_id[:] = KEY
    state.node_id[:] = [77, 11]
    state.arc[:] = [10, 17]
    state.fixed[:] = [True, False]
    state.position[..., 0] = [0, 4]
    state.position[..., 1] = np.arange(count)[:, None, None] + offset
    state.reference_length[:] = 2
    state.mass[:] = 3
    state.temperature[:] = 23
    state.plastic_stretch[:] = .5
    state.momentum[:] = [1, -2, 4]
    state.internal_extension[:, 0, 0] = np.arange(count) + .25 + offset
    data = step.pack(MODEL, state, length=np.full_like(state.mass, 5 + offset))
    for name in step.SCRATCH:
        data[name].fill(42 + offset)
    return data


@pytest.mark.simulator
def test_formal_replay():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.cable.core import cable_step_entry as entry

    program = entry.build(MODEL, iterations=1)
    materials = {KEY: batch.Binding(0, 0, 1)}
    data = chain()
    for speed, length, change, position, velocity, tension in (
        (-2, 3, -2, 3, -1, 2), (4, 6, 3, 3, 0, 0), (-6, 2, -4, 2, -1, 2),
    ):
        saved = restart.export(MODEL, data)
        resumed = restart.restore(MODEL, saved, chain(offset=1))
        bound = entry.bind(MODEL, resumed, materials, 1, speed=speed, min_length=2, max_length=6,
                           external_force=[1, 0, 0])
        with _testing.simulator_only():
            result = entry.unpack(MODEL, resumed, program.simulate(bound))
        equal(result['position'][0, 0], [[0, 0, 0], [position, 0, 0]])
        equal(result['velocity'][0, 0], [[0, 0, 0], [velocity, 0, 0]])
        equal(result['length'], length)
        equal(result['actual_change'], change)
        equal(result['tension'], tension)
        equal(result['work'], -change * tension)
        extension = max(0, float(data['position'][0, 0, 1, 0]) - 2.5)
        history = float(data['internal_extension'][0, 0, 0])
        expected = extension + (history - extension) * math.exp(-1)
        error = abs(float(result['internal_extension'][0, 0, 0]) - expected)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(expected)))
        assert ratio <= 1
        for name in ('arc', 'mass', 'reference_length', 'plastic_stretch', 'temperature', 'momentum'):
            equal(result[name], data[name])
        data = result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_relocated_sparse_supports(dtype):
    model = step.Dimensions(2, 5)
    state = batch.empty(1, 2, 5, dtype)
    state.cable_id[:] = [KEY, 9]
    state.node_id[:] = [91, -1, 3, 8, -1]
    state.arc[:] = [1, 0, 3, 7, 0]
    state.fixed[:] = [True, False, False, True, False]
    state.position[0, :, 2] = [3, 4, 0]
    state.position[0, :, 3] = [3, 4, 2]
    state.velocity[0, 0, 3] = [1, -2, 3]
    state.reference_length[:] = [4, 0, 8, 0]
    state.mass[:] = [6, 0, 2, 0]
    state.momentum[0, 1, 2] = [4, -1, 5]
    state.internal_extension[0, 0] = [.25, 0, .75, 0]
    moving = np.array([[[False, True], [False, False]]])
    data = step.pack(model, state, length=state.mass + 1, moving=moving)
    saved = restart.export(model, data)
    target = batch.empty(1, 2, 5, dtype)
    target.cable_id[:] = [9, KEY]
    target.reverse[:] = True
    target.node_id[:] = [-1, 8, 3, -1, 91]
    target.arc[:] = [0, 7, 3, 0, 1]
    target.fixed[:] = [False, True, False, False, True]
    target.reference_length[:] = 1
    initial = step.pack(model, target, length=target.mass, moving=moving[:, ::-1])
    result = restart.restore(model, saved, initial)
    step.validate(model, result)
    equal(result['endpoint_id'], [[[91, 8], [91, 8]]])
    equal(result['moving'], moving[:, ::-1])
    equal(result['actual_length'][0], [[0, 2, 5, 0]] * 2)
    equal(result['length'][0], [[0, 3, 7, 0]] * 2)
    equal(result['reference_length'][0], [[1, 8, 4, 1]] * 2)
    equal(result['internal_extension'][0, 1], [0, .75, .25, 0])
    equal(result['momentum'][0, 0, 1], [4, -1, 5])
    equal(result['position'][0, 1, 1], [3, 4, 2])
    equal(result['velocity'][0, 1, 1], [1, -2, 3])
    initial['arc'][0, 1, 2] = 4
    with pytest.raises(ValueError, match='material interval'):
        restart.restore(model, saved, initial)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count, rows', [(1, []), (7, [5, 1]), (129, [128, 0, 127])])
def test_async(dtype, count, rows):
    data = chain(count, dtype)
    saved = restart.export(MODEL, data)
    assert set(saved) == set(step.BINDING.reads)
    data['position'].fill(-1)
    target = chain(count, dtype, 10)
    target['position'][..., 1, 0] = 9
    mask = np.zeros(count, bool)
    mask[rows] = True
    result = restart.restore(MODEL, saved, target, rows)
    second = restart.restore(MODEL, restart.export(MODEL, chain(count, dtype, 3)), result, ~mask)
    original = chain(count, dtype)
    for name, value in result.items():
        assert not np.shares_memory(value, target[name])
        equal(value[~mask], target[name][~mask], strict=True)
        equal(second[name][mask], value[mask], strict=True)
        if name in saved:
            assert not np.shares_memory(value, saved[name])
            equal(value[mask], original[name][mask], strict=True)
        else:
            equal(value[mask], 4 if name == 'actual_length' else 0)
    equal(second['length'][~mask], 8)
    equal(second['internal_extension'][~mask, 0, 0], np.arange(count)[~mask] + 3.25)


@pytest.mark.parametrize('field', ['arc', 'node_id', 'endpoint_id', 'fixed', 'moving', 'cable_id'])
def test_incompatible_last_row(field):
    saved = restart.export(MODEL, chain(7))
    target = chain(7, offset=2)
    if field == 'node_id':
        target['node_id'][6] = target['endpoint_id'][6] = [11, 77]
    elif field == 'fixed':
        target['fixed'][6] = target['endpoint_fixed'][6] = [False, True]
    elif field == 'moving':
        target[field][6, 0, 0] = True
    else:
        target[field][6] += 1
    before = {name: value.copy() for name, value in target.items()}
    with pytest.raises(ValueError):
        restart.restore(MODEL, saved, target, [0, 6])
    for name in before:
        equal(target[name], before[name])


def test_overlapping_restores_ignore_unselected_topology():
    target = chain(7, offset=1)
    target['cable_id'][4] = 55
    first = restart.restore(MODEL, restart.export(MODEL, chain(7)), target, [3, 0])
    second = restart.restore(MODEL, restart.export(MODEL, chain(7, offset=2)), first, [6, 3])
    equal(second['length'][:, 0, 0], [5, 6, 6, 7, 6, 6, 7])
    equal(second['internal_extension'][:, 0, 0], [.25, 2.25, 3.25, 5.25, 5.25, 6.25, 8.25])
    equal(second['cable_id'][4], 55)
    equal(second['reaction'][4], 43)


@pytest.mark.parametrize('field', ['arc', 'length', 'internal_extension', 'endpoint_id', 'tension', 'mass'])
def test_invalid_archive(field):
    target = chain()
    saved = restart.export(MODEL, target)
    if field == 'mass':
        del saved[field]
    elif field == 'tension':
        saved[field] = target[field].copy()
    elif field == 'endpoint_id':
        saved[field][:] = [11, 77]
    elif field == 'arc':
        saved[field][:] = 10
    else:
        saved[field][:] = -1
    with pytest.raises(ValueError):
        restart.restore(MODEL, saved, target)


@pytest.mark.parametrize('rows', [[-1], [1], [0, 0], [0.0], [True, False], [[0]]])
def test_bad_selection(rows):
    target = chain()
    with pytest.raises(ValueError):
        restart.restore(MODEL, restart.export(MODEL, target), target, rows)


@pytest.mark.parametrize('size', [0, 1])
def test_no_segments(size):
    model = step.Dimensions(1, size)
    state = batch.empty(1, 1, size, np.float32)
    if size:
        state.cable_id[:] = 3
        state.node_id[:] = 7
        state.position[:] = 2
    data = step.pack(model, state, length=state.mass)
    saved = restart.export(model, data)
    data['position'].fill(0)
    result = restart.restore(model, saved, data)
    equal(result['position'], state.position)
    assert not result['actual_length'].size
