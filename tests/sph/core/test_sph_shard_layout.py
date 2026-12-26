import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.core import sph_shard_layout
from neuron_sim.runtime import step_extension
from neuron_sim.sph.core.step_sph import host as step_sph
from neuron_sim.sim import Sim
from neuron_sim.sph.core import sph_step_state as step
from tests.sph.core.test_sph_step_state import initial

XML = '<mujoco><worldbody><body><joint type="slide"/><geom size=".1" mass="1"/></body></worldbody></mujoco>'


def _batch(nenv=7, particles=5, walls=True):
    config = step_sph.Config(particles, min(3, particles * (particles - 1) // 2), nparam=4,
                             nboundary=2 if walls else 0, nwall=2 if walls else 0, nboundary_pair=2 if walls else 0)
    sim = Sim(XML, nenv=nenv, device='sim')
    data = initial(config, nenv)
    for env in range(nenv):
        data.valid[env] = np.arange(particles)[::-1] < env % (particles + 1)
        data.generation[env] = 2**41 + env
        data.temperature[env] = 100 * env + np.arange(particles)
        data.pos[env] = np.arange(particles * 3).reshape(-1, 3) + env * 20
        if walls:
            data.boundary_valid[env] = [True, env % 2]
            data.wall_id[env] = [1, 0]
            data.boundary_pos[env] = env + .5
            data.boundary_pair[env] = [[particles - 1, 0], [0, 1]]
            data.boundary_pair_valid[env] = [env > 0, env % 2]
    step_sph.enable(sim, config, data)
    return sim


def _apply(transfers, source, target):
    for move in transfers:
        value = move.fill if move.source is None else source[move.name].reshape(-1)[move.source]
        target[move.name].reshape(-1)[move.target] = value


@pytest.mark.parametrize('nenv,particles,walls', [(1, 0, False), (1, 1, False), (7, 5, True), (129, 4, True)])
def test_all_formal_offsets_and_inverse(nenv, particles, walls):
    sim = _batch(nenv, particles, walls)
    groups = [range(nenv - 1, -1, -2), [], range(nenv - 2, -1, -2)]
    mapping = sph_shard_layout.build(sim._model, sim._data, groups)
    arrays = step_extension.read_state(sim)
    for shard, ids in enumerate(groups):
        for row, env in enumerate(ids):
            forward = mapping.split(env)
            backward = mapping.reassemble(env)
            for moves, reverse in ((forward, False), (backward, True)):
                assert len(moves) == len(arrays)
                assert {move.name for move in moves} == arrays.keys()
                for move in moves:
                    assert move.shard == shard
                    array = arrays[move.name]
                    width = array[env].size
                    src, dst = (row, env) if reverse else (env, row)
                    assert move.target == slice(dst * width, (dst + 1) * width)
                    name = move.name.removeprefix('sph_')
                    if name in (*step.CACHE, 'cache_pair_valid') or (not reverse and name in step.SCRATCH):
                        assert move.source is None and move.fill is not None
                    else:
                        assert move.source == slice(src * width, (src + 1) * width)
                        assert move.fill is None


def test_reshard_tail_has_no_old_row_or_padding_addresses():
    sim = _batch(129)
    first = sph_shard_layout.build(sim._model, sim._data, [range(128, -1, -1)])
    second = sph_shard_layout.build(sim._model, sim._data, [[128, 0], range(1, 128)])
    assert first.placement.shards[0].padded == 256
    for mapping, row in ((first, 128), (second, 1)):
        moves = {move.name: move for move in mapping.split(0)}
        assert moves['sph_particle_id'].target == slice(row * 10, (row + 1) * 10)
        assert moves['sph_cache_pair'].target == slice(row * 20, (row + 1) * 20)
        assert moves['sph_cache_pair'].source is None
        assert moves['sph_pair'].target == slice(row * 6, (row + 1) * 6)
        assert moves['sph_pair'].source is None
        with pytest.raises(ValueError):
            mapping.reassemble(129)


def test_poisoned_search_empty_and_full_rows():
    sim = _batch()
    mapping = sph_shard_layout.build(sim._model, sim._data, [[5, 0], [6, 1, 4, 2, 3]])
    source = step_extension.read_state(sim)
    for name in step.CACHE + step.SCRATCH:
        source['sph_' + name].fill(77)
    local = _batch(2)
    target = {name: getattr(local._data, name) for name in source}
    for env in (5, 0):
        _apply(mapping.split(env), source, target)
    snapshot = step_sph.read_state(local)
    assert_array_equal(snapshot.valid.sum(axis=1), [5, 0])
    assert_array_equal(step.rebuild_mask(step_sph._config(local._model), snapshot), [True, True])
    for name in ('cache_pair', 'pair', 'periodic_pair', 'cell_particle', 'cache_particle_id', 'cache_generation'):
        assert_array_equal(getattr(snapshot, name), -1)
    for name in ('cache_valid', 'cache_pair_valid', 'pair_valid', 'periodic_pair_valid', 'count', 'cache_pos'):
        assert_array_equal(getattr(snapshot, name), 0)
    for name in step.STATE + step.INPUT:
        assert_array_equal(target['sph_' + name], source['sph_' + name][[5, 0]], strict=True)
    target['sph_cache_pair'].fill(999)
    target['sph_cache_pair_valid'].fill(True)
    target['sph_cache_smoothing_length'].fill(1)
    _apply(mapping.reassemble(5), target, source)
    assert_array_equal(source['sph_cache_pair'][5], -1)
    assert not source['sph_cache_pair_valid'][5].any()
    assert source['sph_cache_smoothing_length'][5] == 0
    assert_array_equal(source['sph_cache_pair'][0], 77)


def test_live_wall_inputs_and_only_selected_environment_written_back():
    sim = _batch()
    mapping = sph_shard_layout.build(sim._model, sim._data, [[3, 6, 1], [0, 2, 4, 5]])
    state = step_sph.read_state(sim)
    state.boundary_pair[1] = [[2, 1], [4, 0]]
    state.wall_id[1] = [0, 1]
    state.wall_vel[1] = 31
    step_sph.write(sim, boundary_pair=state.boundary_pair, wall_id=state.wall_id, wall_vel=state.wall_vel)
    source = step_extension.read_state(sim)
    target = {name: np.full_like(array[:3], 13) for name, array in source.items()}
    _apply(mapping.split(1), source, target)
    for name in step.INPUT:
        assert_array_equal(target['sph_' + name][2], source['sph_' + name][1], strict=True)
    target['sph_wall_vel'][2] = -4
    target['sph_pair'][2, 0] = [1, 4]
    target['sph_reaction'][2] = 18
    before = step_extension.read_state(sim)
    _apply(mapping.reassemble(1), target, source)
    assert_array_equal(source['sph_wall_vel'][1], -4)
    assert_array_equal(source['sph_pair'][1, 0], [1, 4])
    assert_array_equal(source['sph_reaction'][1], 18)
    for name, value in source.items():
        others = [0, 2, 3, 4, 5, 6]
        assert_array_equal(value[others], before[name][others], strict=True)


@pytest.mark.parametrize('slots', [(), (4,), (3, 0, 4), (4, 3, 2, 1, 0)])
@pytest.mark.parametrize('reverse', [False, True])
def test_particle_selection_no_collateral_writes(slots, reverse):
    sim = _batch()
    mapping = sph_shard_layout.build(sim._model, sim._data, [[6, 5, 0], [1, 2, 3, 4]])
    arrays = step_extension.read_state(sim)
    source = {name: np.arange(value.size).reshape(value.shape).astype(value.dtype) for name, value in arrays.items()}
    target = {name: np.full_like(value, -7) for name, value in arrays.items()}
    expected = {name: value.copy() for name, value in target.items()}
    src, dst = (1, 5) if reverse else (5, 1)
    for name in (*step.STATE, 'external_force'):
        if name != 'next_id':
            for slot in slots:
                expected['sph_' + name][dst, slot] = source['sph_' + name][src, slot]
    moves = mapping.particles(5, slots, reverse=reverse)
    assert len(moves) == len(slots) * len(step.STATE)
    _apply(moves, source, target)
    for name in target:
        assert_array_equal(target[name], expected[name], strict=True, err_msg=name)


@pytest.mark.parametrize('slots', [(1, 1), (-1,), (5,), (True,), (2.5,)])
def test_bad_particle_selection(slots):
    sim = _batch()
    mapping = sph_shard_layout.build(sim._model, sim._data, 2)
    with pytest.raises(ValueError):
        mapping.particles(3, slots)


def test_binding_and_partition_guards():
    sim = _batch(3)
    other = _batch(3)
    with pytest.raises(ValueError, match='another model'):
        sph_shard_layout.build(sim._model, other._data, 2)
    for groups in ([[0], [1]], [[0, 1], [1, 2]], [[0, 1], [3]]):
        with pytest.raises(ValueError):
            sph_shard_layout.build(sim._model, sim._data, groups)
    bare = Sim(XML, nenv=3, device='sim')
    with pytest.raises(ValueError, match='not enabled'):
        sph_shard_layout.build(bare._model, bare._data, 2)
