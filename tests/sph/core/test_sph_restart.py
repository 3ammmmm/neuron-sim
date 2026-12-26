from io import BytesIO

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.core import sph_restart as restart
from neuron_sim.sph.core import sph_step_state as step
from tests.sph.core import test_sph_step_entry as entry
from tests.sph.core.test_sph_step_state import SPECS, initial


def test_manifest():
    assert set(restart.PERSISTENT) == (set(step.BINDING.reads) & set(step.BINDING.writes)) - set(step.CACHE)
    assert set(restart.REFRESH) == set(step.BINDING.reads) - set(step.BINDING.writes)
    assert set(restart.INVALIDATE) == (set(step.BINDING.writes) - set(step.STATE)
                                       | {'boundary_pair', 'boundary_pair_valid'})
    assert not set(step.BOUNDARY_OUTPUTS) & set(restart.PERSISTENT)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('size', [0, 1, 5])
def test_roundtrip(dtype, size):
    model = step.Dimensions(size, size, nparam=4, periodic=(True, False, True))
    data = initial(model, 7, dtype)
    data.valid[::2] = False
    data.valid[:, 1::2] = False
    data.next_id[:] += np.arange(7) + 2**45
    data.generation[:] = 2**46 + np.arange(size)
    data.material_id[:] = 2**48 + np.arange(size)
    data.crossings[..., 2] = -2**35 - np.arange(size)
    for index, name in enumerate(('pos', 'vel', 'temperature', 'mass', 'smoothing_length', 'material_params')):
        value = getattr(data, name)
        value[:] = np.arange(value.size).reshape(value.shape) + index + .25
    snapshot = restart.save(model, SPECS, data)
    assert set(snapshot) == set(step.STATE)
    stream = BytesIO()
    np.savez(stream, **snapshot)
    stream.seek(0)
    with np.load(stream, allow_pickle=False) as archive:
        result = restart.restore(model, SPECS, initial(model, 7, dtype), archive)
    for name in step.STATE:
        expected = getattr(data, name)
        assert not np.shares_memory(snapshot[name], expected)
        assert_array_equal(getattr(result, name), expected, strict=True, err_msg=name)


@pytest.mark.parametrize('mask', [False, True])
def test_per_environment_permutation_and_isolation(mask):
    model = step.Dimensions(4, 3, nparam=5, nboundary=2, nwall=1, nboundary_pair=2)
    source = initial(model, 129)
    source.valid[:, 1::2] = False
    source.valid[128] = True
    source.next_id[:] += np.arange(129) + 17
    for index, name in enumerate(('generation', 'material_id', 'crossings', 'pos', 'vel', 'mass',
                                  'temperature', 'smoothing_length', 'material_params')):
        value = getattr(source, name)
        value[:] = index + np.arange(value.size).reshape(value.shape) + 1
    snapshot = restart.save(model, SPECS, source)
    target = initial(model, 129)
    for name in step.CACHE + step.SCRATCH:
        getattr(target, name).fill(7)
    target.wall_vel[..., 1] = 3
    target.boundary_pos[..., 0] = .25
    target.boundary_pair[:] = [[0, 0], [2, 1]]
    target.boundary_pair_valid[:] = True
    target.external_force[..., 2] = -1
    selected = np.isin(np.arange(129), [2, 128])
    rows = [2, 128] if mask else [128, 2]
    slots = [[2, 0, 3, 1], [1, 3, 0, 2]]
    result = restart.restore(model, SPECS, target, snapshot, selected if mask else rows, slots=slots)
    for spec in SPECS:
        name = spec.name
        actual = getattr(result, name)
        original = getattr(target, name)
        assert not np.shares_memory(actual, original)
        assert_array_equal(actual[~selected], original[~selected], err_msg=name)
        if name in step.STATE:
            assert not np.shares_memory(actual, snapshot[name])
            for row, order in zip(rows, slots, strict=True):
                expected = getattr(source, name)[row]
                assert_array_equal(actual[row], expected if name == 'next_id' else expected[order], err_msg=name)
        elif name in step.INPUT and name not in ('boundary_pair', 'boundary_pair_valid'):
            assert_array_equal(actual[rows], original[rows], err_msg=name)
        else:
            assert_array_equal(actual[rows], spec.zero, err_msg=name)


@pytest.mark.parametrize('size', [0, 3])
def test_invalidate_even_matching_empty_cache(size):
    model = step.Dimensions(size, 0)
    data = initial(model, 7)
    data.valid[1::2] = False
    data.cache_valid[:] = data.valid
    data.cache_particle_id[:] = data.particle_id
    data.cache_generation[:] = data.generation
    data.cache_smoothing_length[:] = data.support
    data.cache_pair[:] = 0
    data.cache_pair_valid[:] = True
    assert not step.rebuild_mask(model, data).any()
    snapshot = restart.save(model, SPECS, data)
    result = restart.restore(model, SPECS, data, snapshot, [0, 1, 6])
    assert_array_equal(step.rebuild_mask(model, result), [True, True, False, False, False, False, True])
    assert_array_equal(result.cache_pair[[0, 1, 6]], -1)
    assert not result.cache_pair_valid[[0, 1, 6]].any()
    assert_array_equal(result.cache_pair[2:6], 0)


@pytest.mark.parametrize('name', step.STATE)
def test_missing_state_rejected(name):
    model = step.Dimensions(2, 1)
    data = initial(model)
    snapshot = restart.save(model, SPECS, data)
    del snapshot[name]
    with pytest.raises(ValueError, match='fields'):
        restart.restore(model, SPECS, data, snapshot)


@pytest.mark.parametrize('fault', ['extra', 'dtype', 'shape', 'duplicate', 'cursor', 'generation'])
def test_invalid_snapshot(fault):
    model = step.Dimensions(3, 2)
    data = initial(model)
    snapshot = restart.save(model, SPECS, data)
    if fault == 'extra':
        snapshot['cache_pair'] = data.cache_pair
    elif fault == 'dtype':
        snapshot['particle_id'] = snapshot['particle_id'].astype(np.int32)
    elif fault == 'shape':
        snapshot['mass'] = snapshot['mass'][:, :1]
    elif fault == 'duplicate':
        snapshot['particle_id'][0, 1] = snapshot['particle_id'][0, 0]
    elif fault == 'cursor':
        snapshot['next_id'][:] = snapshot['particle_id'].max()
    else:
        snapshot['generation'][0, 1] = -1
    with pytest.raises(ValueError):
        restart.restore(model, SPECS, data, snapshot)


@pytest.mark.parametrize('rows, slots', [([0, 0], None), ([-1], None), ([2], None), ([True], None),
                                       ([.5], None), (None, [1, 1]), (None, [0, 2]), (None, [0., 1.]),
                                       ([1], [[0, 1], [1, 0]])])
def test_bad_selection(rows, slots):
    model = step.Dimensions(2, 1)
    data = initial(model, 2)
    with pytest.raises(ValueError):
        restart.restore(model, SPECS, data, restart.save(model, SPECS, data), rows, slots=slots)


def test_empty_selection():
    model = step.Dimensions(2, 1)
    target = initial(model, 7)
    target.density.fill(4)
    source = initial(model, 7)
    source.valid.fill(False)
    result = restart.restore(model, SPECS, target, restart.save(model, SPECS, source), [], slots=[1, 0])
    for spec in SPECS:
        assert_array_equal(getattr(result, spec.name), getattr(target, spec.name), strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('walls, reorder', [(False, False), (True, False), (True, True)])
def test_next_formal_step(walls, reorder):
    from neuron_sim.sph.core import sph_step_entry

    if walls:
        model = entry.Model(3, 3, nboundary=2, nwall=2, nboundary_pair=3)
        start = entry._walls(model)
    else:
        model = entry.Model(3, 3)
        start = entry._cloud(model)
    plan = sph_step_entry.build(model)

    def advance(data):
        return plan.run(data, lambda leaf, *args: leaf.simulate_batch(*args))

    first = advance(start)
    snapshot = restart.save(model, SPECS, first)
    continuous = entry._refresh(first, walls) if walls else first
    slots = [2, 0, 1] if reorder else None
    restored = restart.restore(model, SPECS, initial(model, start.nenv), snapshot, slots=slots)
    for name in step.INPUT:
        getattr(restored, name)[:] = getattr(continuous, name)
    if reorder:
        restored.external_force[:] = continuous.external_force[:, slots]
        restored.boundary_pair[..., 0] = np.argsort(slots)[continuous.boundary_pair[..., 0]]
    expected = advance(continuous)
    actual = advance(restored)
    assert actual.rebuild.all() and not expected.rebuild.all()
    step.check_batch_pairs(model, restored, actual)
    step.check_fluid_pairs(model, restored, actual)
    for name in step.STATE + ('density', 'pressure', 'total_force'):
        reference = getattr(expected, name)
        if reorder and name != 'next_id':
            reference = reference[:, slots]
        assert_array_equal(getattr(actual, name), reference, strict=True, err_msg=name)
    if not reorder:
        for name in step.SCRATCH:
            if name not in ('rebuild', 'cache_pair_valid'):
                assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True, err_msg=name)
    if walls:
        assert_array_equal(actual.reaction, expected.reaction)
        assert_array_equal(actual.torque, expected.torque)
        assert not np.array_equal(first.wall_vel, restored.wall_vel)
        assert np.any(actual.reaction) and not np.array_equal(first.reaction, actual.reaction)


@pytest.mark.parametrize('snapshot', [b'PK\x03\x04', 'checkpoint.npz', object(), None])
def test_restore_refuses_what_is_not_a_snapshot_mapping(snapshot):
    """The bytes of pbd_restart, a path or another tool's Snapshot object: ValueError, not TypeError."""
    model = step.Dimensions(3, 3, nparam=4)
    with pytest.raises(ValueError, match='mapping returned by save'):
        restart.restore(model, SPECS, initial(model, 2), snapshot)


def test_restore_refuses_another_topic_and_another_batch():
    model = step.Dimensions(3, 3, nparam=4)
    with pytest.raises(ValueError, match='unexpected or missing'):
        restart.restore(model, SPECS, initial(model, 2), {'xpos': np.zeros((2, 3, 3))})
    snapshot = restart.save(model, SPECS, initial(model, 3))
    with pytest.raises(ValueError, match='shape or dtype'):
        restart.restore(model, SPECS, initial(model, 2), snapshot)


def test_a_diverged_row_stays_in_its_row():
    """A row whose particles went to NaN before the save is restored as NaN; the other rows as saved."""
    model = step.Dimensions(3, 3, nparam=4)
    source = initial(model, 3, np.float64)
    source.pos[1] = np.nan
    source.vel[1] = np.nan
    snapshot = restart.save(model, SPECS, source)
    result = restart.restore(model, SPECS, initial(model, 3, np.float64), snapshot)
    for name in ('pos', 'vel'):
        assert np.isnan(getattr(result, name)[1]).all()
        assert_array_equal(getattr(result, name)[[0, 2]], getattr(source, name)[[0, 2]])
