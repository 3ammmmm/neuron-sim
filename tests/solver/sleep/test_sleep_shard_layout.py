from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.render.lighting import step_lighting
from neuron_sim.render.texture import step_texture
from neuron_sim.runtime import plan
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.runtime.flags import bit
from neuron_sim.runtime.shard.shard_state_migration import Shard
from neuron_sim.solver.sleep.sleep_shard_layout import plan_sleep_migration
from neuron_sim.sim import Sim
from neuron_sim.types import Binding

XML = '<mujoco><option timestep="0.125"/></mujoco>'


def _sim(count=3, dtype=np.float32, **sizes):
    sim = Sim(XML, count, 'reference', dtype)
    step_sleep.enable(sim, nbody=4, nedge=2, linear_threshold=1, angular_threshold=1,
                      sleep_duration=3 / 8, **sizes)
    return sim


def _shards(rows):
    return [Shard(core, len(ids), tuple(zip(ids[::-1], reversed(range(len(ids))), strict=True)))
            for core, ids in rows.items()]


def test_extension_roles_and_dimensions():
    sim = _sim(nsupport=3, nattachment=5)
    result = plan_sleep_migration(sim._model, [], [])

    def names(group):
        return {spec.name.removeprefix('sleep_') for spec in group}

    assert names(result.history) == {'xpos', 'xquat', 'qvel', 'qacc_warmstart', 'quiet_time', 'sleeping',
                                     'body_island', 'nisland', 'flags'}
    assert names(result.events) == {'wake_request', 'xfrc_applied', 'reset'}
    assert names(result.masks) == {'active', 'wake', 'first_awake'}
    assert names(result.scratch) == {'solver_seed'}
    assert names(result.inputs) == {'fixed', 'qacc', 'inv_mass', 'inv_inertia', 'edges', 'valid', 'support_xpos',
                                    'support_xquat', 'attachments', 'local_anchor', 'enabled'}
    fields = result.fields + result.scratch
    assert len(fields) == len({spec.name for spec in fields}) == 27
    for spec in fields:
        column = getattr(sim._data, spec.name)
        assert column.shape == (3, *spec.shape)
        assert column.dtype == {'real': np.float32, 'bool': np.bool_, 'int': np.int32}[spec.kind]


@pytest.mark.parametrize('count', [0, 1, 7, 127, 128, 129, 257])
def test_live_rows_only(count):
    ids = np.arange(count, dtype=np.int64) * 71 + 2**34
    before = {8: ids[::2], 3: ids[1::2], 9: [17]}
    selected = np.random.default_rng(1418).permutation(ids)
    after = {core: selected[start:start + 128] for core, start in enumerate(range(0, count, 128))}
    moves = plan_sleep_migration(_sim()._model, _shards(before), _shards(after)).transfers
    assert len(moves) == count
    assert sorted(move.env_id for move in moves) == list(ids)
    for move in moves:
        assert before[move.source.core][move.source.local] == move.env_id
        assert after[move.target.core][move.target.local] == move.env_id
        assert move.action == 'migrate'


@pytest.mark.parametrize(('target', 'error'), [
    (Shard(2, 2, [(10, 0), (10, 1)]), 'duplicate env_id'),
    (Shard(2, 2, [(10, 0), (20, 0)]), 'duplicate slot'),
    (Shard(2, 1, [(10, 1)]), 'padding'),
    (Shard(2, 1, [(30, 0)]), 'missing source'),
])
def test_ambiguous_or_unbacked_event_destination(target, error):
    with pytest.raises(ValueError, match=error):
        plan_sleep_migration(_sim()._model, _shards({1: [10, 20]}), [target])


def test_requires_local_advance():
    with pytest.raises(ValueError, match='advance'):
        plan_sleep_migration(Sim(XML)._model, [], [])
    model = _sim()._model
    advance, = plan.declarations(model)
    broken = replace(advance, state=advance.state[:-1])
    with pytest.raises(ValueError, match='state'):
        plan_sleep_migration(replace(model, stat={plan.EXTENSION_KEY: (broken,)}), [], [])


@pytest.mark.parametrize('chain', [step_texture.CHAIN, step_lighting.LIGHTING])
def test_render_chain_beside_advance(chain):
    model = _sim()._model
    advance, = plan.declarations(model)
    base = plan_sleep_migration(model, _shards({1: [10, 20]}), _shards({2: [20, 10]}))
    mixed = replace(model, stat={plan.EXTENSION_KEY: (advance, chain)})
    assert plan_sleep_migration(mixed, _shards({1: [10, 20]}), _shards({2: [20, 10]})) == base


def test_variant_state_is_history():
    model = _sim()._model
    advance, = plan.declarations(model)
    memory = FieldSpec('sleep_test_memory', (4,), 'real', 'sleep_step', 'sleep_test_memory')
    variant = step_sleep._variant(advance, (), (memory,))
    base = plan_sleep_migration(model, [], [])
    result = plan_sleep_migration(replace(model, stat={plan.EXTENSION_KEY: (variant,)}), [], [])
    assert result.history == (*base.history, memory)
    assert (result.inputs, result.events, result.masks, result.scratch) == (
        base.inputs, base.events, base.masks, base.scratch)
    binding = Binding(step_sleep.BINDING.segment, variant.binding.reads, step_sleep.BINDING.writes)
    read_only = replace(variant, binding=binding)
    with pytest.raises(ValueError, match='advance'):
        plan_sleep_migration(replace(model, stat={plan.EXTENSION_KEY: (read_only,)}), [], [])


def _copy_snapshot(model, data, order):
    result = plan_sleep_migration(model, _shards({7: [0, 1], 4: [2]}),
                                  _shards({7: order[:2], 4: order[2:]}))
    offsets = {7: 0, 4: 2}
    columns = {spec.name: np.zeros_like(getattr(data, spec.name)) for spec in result.fields}
    assert len(result.transfers) == len(order)
    for move in result.transfers:
        source = offsets[move.source.core] + move.source.local
        target = offsets[move.target.core] + move.target.local
        assert source == move.env_id == order[target]
        assert move.action == ('keep' if source == target else 'migrate')
        for name, column in columns.items():
            column[target] = getattr(data, name)[source]
    for name in set(step_sleep.BINDING.reads + step_sleep.BINDING.writes) - {'sleep_solver_seed'}:
        assert columns[name].tobytes() == getattr(data, name)[order].tobytes(), name
    return data.replace(**columns, sleep_solver_seed=np.full_like(data.sleep_solver_seed, np.nan))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('order', [[2, 0, 1], [1, 0, 2]])
def test_staggered_pairs_and_one_shot_events(dtype, order):
    sim = _sim(dtype=dtype)
    ticks = np.array([[0, 1], [2, 0], [1, 2]])
    step_sleep.write(sim, quiet_time=np.repeat(ticks, 2, axis=1).astype(dtype) / 8,
                     edges=np.tile(np.array([[0, 1], [2, 3]], np.int32), (3, 1, 1)),
                     valid=np.ones((3, 2), bool), inv_mass=np.ones((3, 4), dtype))
    data = sim._data
    rows = [0, 1, 2]
    requests = {2: (1, 0), 3: (2, 3), 4: (1, 2)}
    for frame in range(1, 6):
        wake = np.zeros((3, 2), bool)
        if frame in requests:
            env, body = requests[frame]
            data.sleep_wake_request[rows.index(env), body] = True
            wake[env, body // 2] = True
        if frame == 3:
            data.sleep_xfrc_applied[0, 3, 0] = 2
            wake[0, 1] = True
            data = _copy_snapshot(sim._model, data, order)
            rows = order
        first = wake & (ticks == 3)
        ticks = np.where(wake, 0, np.minimum(ticks + 1, 3))
        data = step_sleep.run(sim._model, data)
        for name, expected in [('quiet_time', ticks / 8), ('sleeping', ticks == 3), ('active', ticks < 3),
                               ('wake', wake), ('first_awake', first)]:
            equal(getattr(data, 'sleep_' + name), np.repeat(expected[rows], 2, axis=1), err_msg=name)
        equal(data.sleep_body_island, np.tile([0, 0, 1, 1], (3, 1)))
        equal(data.sleep_nisland, 2)
        equal(data.sleep_wake_request, False)
        equal(data.sleep_xfrc_applied, 0)
        assert np.isfinite(data.sleep_solver_seed).all()
        velocity = np.zeros((3, 4, 6), dtype)
        if frame >= 3:
            velocity[rows.index(0), 3, 0] = 1 / 4
        equal(data.sleep_qvel, velocity)


def test_held_events_and_pending_reset():
    sim = _sim()
    data = sim._data
    data.sleep_flags[1] = 1 << bit('BAD_STATE')
    data.sleep_quiet_time[:] = 1 / 8
    data.sleep_reset[:2] = True
    data.sleep_wake_request[1, 2] = True
    data.sleep_xfrc_applied[1, 3, 4] = -2
    held = step_sleep.run(sim._model, _copy_snapshot(sim._model, data, [1, 2, 0]))
    equal(held.sleep_reset, [True, False, False])
    equal(held.sleep_quiet_time, np.repeat([[1 / 8], [2 / 8], [0]], 4, axis=1))
    equal(held.sleep_wake_request, data.sleep_wake_request[[1, 2, 0]])
    equal(held.sleep_xfrc_applied, data.sleep_xfrc_applied[[1, 2, 0]])
    equal(held.sleep_active[2], False)


def test_new_edges_not_saved_labels_determine_wake():
    sim = _sim()
    data = sim._data
    data.sleep_sleeping[:] = True
    data.sleep_quiet_time[:] = 3 / 8
    data.sleep_body_island[:] = [0, 0, 1, 1]
    data.sleep_nisland[:] = 2
    data.sleep_edges[:] = [[0, 2], [1, 3]]
    data.sleep_valid[:] = True
    data.sleep_wake_request[2, 0] = True
    snapshot = _copy_snapshot(sim._model, data, [2, 0, 1])
    equal(snapshot.sleep_body_island[0], [0, 0, 1, 1])
    advanced = step_sleep.run(sim._model, snapshot)
    equal(advanced.sleep_body_island[0], [0, 1, 0, 1])
    equal(advanced.sleep_first_awake[0], [True, False, True, False])
    equal(advanced.sleep_active[1:], False)
