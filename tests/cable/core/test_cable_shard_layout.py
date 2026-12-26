"""Index-only reference for packed, already committed frames."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import plan
from neuron_sim.cable.core import step_cable
from neuron_sim.cable.core.cable_shard_layout import active_segments, cable_shard_layout
from neuron_sim.runtime.shard.shard_state_migration import Shard
from neuron_sim.cable.core import cable_step_state as schema
from neuron_sim.cable.core.cable_batch_state import reference as cable_batch_state

pytestmark = pytest.mark.simulator

MODEL = schema.Dimensions(2, 6)
KEY = 2**57 + 19


def shards(groups):
    return [Shard(core, len(ids), tuple((env, slot) for slot, env in reversed(list(enumerate(ids)))))
            for core, ids in groups.items()]


def frame(count, phase):
    from neuron_sim.cable.core import cable_step_entry

    state = cable_batch_state.empty(count, 2, 6, np.float32)
    state.cable_id[:] = [KEY, KEY + 1]
    state.node_id[:] = [KEY, 7, 11, 29, 33, KEY + 2**21]
    state.node_id[:, 1, 1:3] = -1
    state.reverse[:, 1] = True
    state.fixed[..., 0] = True
    state.fixed[..., -1] = True
    state.arc[:] = np.arange(6) + phase * 2.5 + np.arange(count)[:, None, None] * 8
    state.arc[:, 1] = state.arc[:, 1, ::-1].copy()
    state.reference_length[:] = 0.75
    state.mass[:] = 2
    state.node_id[2::5, 0] = -1
    state.fixed[2::5, 0] = False
    state.cable_id[2::5, 0] = -1
    state.node_id[3::5, 1, 1:] = -1
    state.fixed[3::5, 1, -1] = False
    moving = np.zeros((count, 2, 2), bool)
    moving[:, 1, 1] = True
    target = schema.pack(MODEL, state, length=np.full_like(state.mass, 4.5), moving=moving)
    materials = dict.fromkeys([KEY, KEY + 1], (1, 2, 3, 4, 5))
    speed = np.arange(count * 10, dtype=np.float32).reshape(count, 2, 5) / 128 - phase
    packed = cable_step_entry.bind(MODEL, target, materials, 0.125, speed=speed)
    result = {name: getattr(packed, name).copy() for name in cable_step_entry.BINDING.reads}
    tags = np.arange(packed.initial.size, dtype=np.float32).reshape(packed.initial.shape) + 1
    result['restored'] = tags.copy()
    result['restored'][..., 0] = state.arc
    result['diagnostics'] = tags + 100000
    result['diagnostics'][..., 9] = 4.5 + result['controls'][..., 11] / 8
    result['diagnostics'][..., 11] = 0
    for index in np.ndindex(state.cable_id.shape):
        edges = np.flatnonzero(state.node_id[index] >= 0)[:-1]
        if phase:
            result['diagnostics'][index][edges, 11] = tags[index][edges, 11]
    return result


def blank(source, groups):
    return {core: {name: np.full((len(ids) + 1, *array.shape[1:]), -99, array.dtype)
                   for name, array in source.items()} for core, ids in groups.items()}


def check_rows(source, batches, groups):
    for core, ids in groups.items():
        for name, actual in batches[core].items():
            expected = np.full_like(actual, -99)
            for local, env in enumerate(ids):
                row = source[name][env]
                if name in ('new_ids', 'supports'):
                    expected[local] = row
                if name in ('controls', 'restored'):
                    expected[local, :, :-1] = row[:, :-1]
                    width = 8 if name == 'controls' else 7
                    expected[local, :, -1, :width] = row[:, -1, :width]
                if name == 'diagnostics':
                    expected[local, ..., 6:9] = row[..., 6:9]
                    for column in (9, 11):
                        expected[local, :, :-1, column] = row[:, :-1, column]
            assert_array_equal(actual, expected, err_msg=name)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('phase', [0, 1])
def test_split_shuffle_reassemble(count, phase):
    source = frame(count, phase)
    order = np.random.default_rng(1416).permutation(count)
    groups = {8: order[::2], 3: order[1::2], 2: []}
    whole = {5: range(count)}
    split = cable_shard_layout(MODEL, shards(whole), shards(groups))
    outputs = blank(source, groups)
    split.copy_into({5: source}, outputs)
    split.verify({5: source}, outputs)
    check_rows(source, outputs, groups)
    merged = blank(source, whole)
    cable_shard_layout(MODEL, shards(groups), shards(whole)).copy_into(outputs, merged)
    check_rows(source, merged, whole)


def test_sparse_reversed_and_disabled_segments():
    data = frame(7, 1)
    expected = np.full((7, 2, 5), -1)
    expected[:, 0] = [1, 2, 3, 4, 5]
    expected[:, 1] = [3, -1, -1, 4, 5]
    expected[2, 0] = -1
    expected[3, 1] = -1
    assert_array_equal(active_segments(data['new_ids']), expected)


@pytest.mark.parametrize(('port', 'column', 'name'), [
    ('restored', 0, 'arc'), ('diagnostics', 11, 'tension'), ('diagnostics', 9, 'length'),
    ('supports', 2, 'endpoint_id'), ('new_ids', 5, 'node_id'), ('controls', 11, 'speed'),
])
def test_reject_detached_history(port, column, name):
    source = frame(7, 1)
    groups = {0: [6, 4, 3, 2, 0, 1, 5]}
    migration = cable_shard_layout(MODEL, shards({1: range(7)}), shards(groups))
    output = blank(source, groups)
    migration.copy_into({1: source}, output)
    output[0][port][0, 0, 0, column] += 1
    with pytest.raises(ValueError, match=f'env_id 6: {name} mismatch'):
        migration.verify({1: source}, output)


def test_reel_and_slack_transition_in_place():
    batches = {0: frame(7, 0)}
    fresh = frame(7, 1)
    assert not batches[0]['diagnostics'][..., 11].any()
    assert np.all(fresh['restored'][:, 0, 0, 0] > batches[0]['restored'][:, 0, 2, 0])
    order = [1, 2, 0, 3, 6, 5, 4]
    migration = cable_shard_layout(MODEL, shards({0: range(7)}), shards({0: order}))
    migration.copy_into({0: fresh}, batches)
    assert_array_equal(batches[0]['diagnostics'][..., 11][:, :, :-1], fresh['diagnostics'][order, :, :-1, 11])
    assert batches[0]['diagnostics'][0, 0, 0, 11] > 0
    migration.copy_into(batches, batches)
    twice = np.asarray(order)[order]
    assert_array_equal(batches[0]['restored'][..., 0], fresh['restored'][twice, ..., 0])
    assert_array_equal(batches[0]['diagnostics'][..., 6:9], fresh['diagnostics'][twice, ..., 6:9])


def test_no_history_for_reset_birth_or_release():
    source = frame(3, 1)
    groups = {1: [2, 3, 1]}
    migration = cable_shard_layout(MODEL, shards({0: range(3)}), shards(groups), new_ids=[3], reset_ids=[1])
    outputs = blank(source, groups)
    migration.copy_into({0: source}, outputs)
    check_rows(source, outputs, {1: [2]})


@pytest.mark.simulator
def test_committed_winch_frames():
    from neuron_sim.cable.core import cable_step_entry
    from tests.support import kernel_contract_checks as _testing

    model = schema.Dimensions(1, 4)
    state = cable_batch_state.empty(2, 1, 4, np.float32)
    state.cable_id[:] = KEY
    state.node_id[:] = [1, 2, 3, 4]
    state.position[..., 0] = np.arange(4)
    state.arc[:] = np.arange(4)
    state.fixed[..., 0] = True
    state.reference_length[:] = 1
    state.mass[:] = 1
    target = schema.pack(model, state, length=np.full_like(state.mass, 1.25))
    program = cable_step_entry.build(model)
    groups = {3: [1, 0]}
    migration = cable_shard_layout(model, shards({2: [0, 1]}), shards(groups))
    previous = None
    for phase, speed in enumerate((0.5, -3.0)):
        if phase:
            target['arc'][0] += 2.5
            target['node_id'][0] += 10
            target['endpoint_id'][0] += 10
            target['length'][:] = previous['length']
        data = cable_step_entry.bind(model, target, {KEY: (0, 0, 1, 0, 0)}, 0.25, previous=previous,
                                     speed=speed, max_length=2)
        with _testing.simulator_only():
            commit = program.simulate(data)
        previous = cable_step_entry.unpack(model, target, commit)
        assert bool(np.any(previous['tension'] > 0)) == bool(phase)
        source = {spec.name: getattr(commit, spec.name) for spec in migration.ports}
        output = blank(source, groups)
        migration.copy_into({2: source}, output)
        check_rows(source, output, groups)
        assert_array_equal(output[3]['diagnostics'][:2, :, :-1, 11], previous['tension'][::-1])
        assert_array_equal(output[3]['restored'][:2, ..., 0], target['arc'][::-1])


@pytest.mark.parametrize('port', ['controls', 'restored', 'supports', 'diagnostics'])
def test_bad_port_before_writing(port):
    source = frame(1, 1)
    groups = {0: [0]}
    outputs = blank(source, groups)
    outputs[0][port] = outputs[0][port][..., :-1]
    with pytest.raises(ValueError, match=port):
        cable_shard_layout(MODEL, shards(groups), shards(groups)).copy_into({0: source}, outputs)
    assert_array_equal(outputs[0]['new_ids'], -99)


def test_reject_changed_extension():
    item = step_cable.extension(MODEL)
    model = SimpleNamespace(cache=lambda key, factory: MODEL, stat={plan.EXTENSION_KEY: (replace(item, state=()),)})
    with pytest.raises(ValueError, match='incompatible'):
        cable_shard_layout(model, [], [])
