"""Byte-exact checkpoint replay against independent randomize_step runs."""

from io import BytesIO

import numpy as np
import pytest

from neuron_sim.io.randomization.randomization_restart import restore_randomization, save_randomization
from neuron_sim.io.randomization.randomize_step.static import INERTIA, MATERIAL, STATE
from neuron_sim.io.randomization.randomize_step.reference import randomize_step
from tests.io.randomization.test_randomize_step import PERIOD, WIDTH, _case, _word


def _inputs(dtype=np.float32, size=7):
    case = _case(dtype, size)
    case.update(seed=0xf1234567, channel=0x80000003)
    case['env_ids'] = np.uint32(0xffffffff) - case['env_ids']
    case['episodes'] += np.uint32(0xe0000001)
    case['counts'] = np.resize(np.array([PERIOD - 3, 0x81234567fffffff9, 2**53 + 1, 2**32 - 1], np.uint64), size)
    return case, {name: case[name] for name in ('material', 'inertia', 'ranges')}


def _advance(case, current, selected, apply=None):
    return randomize_step(**dict(case, current=current, counts=current['counts'], selected=selected,
                                 apply=apply, env_ids=current['env_ids'], episodes=current['episodes']))


def _check(actual, expected, rows=slice(None)):
    for name, value in actual.items():
        reference = expected[name][rows]
        assert value.dtype == reference.dtype and value.shape == reference.shape, name
        assert value.tobytes() == reference.tobytes(), name


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('size', [0, 1, 7, 129])
def test_reordered_resume(dtype, size):
    case, config = _inputs(dtype, size)
    rows = np.arange(size)
    order = np.random.default_rng(921).permutation(size)
    first = randomize_step(**case)
    current = _advance(case, first, rows % 4 < 2, rows % 4 == 1)
    stream = BytesIO()
    np.savez(stream, **save_randomization(current, **config))
    stream.seek(0)
    with np.load(stream, allow_pickle=False) as archive:
        restored = restore_randomization(archive, **config, env_ids=case['env_ids'][order])
    assert tuple(restored) == STATE
    _check(restored, current, order)
    reference = _advance(case, randomize_step(**case), rows % 4 < 2, rows % 4 == 1)
    for mask in (rows % 2 == 0, rows % 3 != 0, rows >= 0):
        reference = _advance(case, reference, mask)
        restored = _advance(case, restored, mask[order])
        _check(restored, reference, order)


def test_unsigned_lanes_and_carry():
    case, config = _inputs()
    case['selected'][:] = True
    archive = save_randomization(randomize_step(**case), **config)
    for name in ('seed', 'channel', 'episodes', 'env_ids', 'words', 'counts', 'history_start'):
        assert archive[name].dtype == np.int32
    for row, start in enumerate(case['counts']):
        for name, address in [('history_start', int(start)), ('counts', (int(start) + WIDTH) % PERIOD)]:
            assert archive[name][row].view(np.uint32).tolist() == [address & 0xffffffff, address >> 32]
        assert archive['words'][row].view(np.uint32).tolist() == [_word(case, row, col) for col in range(WIDTH)]
    restored = restore_randomization(archive, **config)
    next_case = dict(case, counts=restored['counts'])
    drawn = _advance(case, restored, case['selected'])
    for row in range(7):
        assert drawn['words'][row, 0] == _word(next_case, row, 0)


def test_split_single_slot_and_body():
    case, config = _inputs()
    case['material']['group'][:] = 0
    for group in ('inertia', 'ranges'):
        for name, value in config[group].items():
            config[group][name] = value[-1:]
    current = randomize_step(**case)
    assert current['words'].shape == (7, 17)
    archive = save_randomization(current, **config)
    expected = _advance(case, randomize_step(**case), np.ones(7, bool))
    for rows in ([6, 2, 0], [4, 3, 1, 5]):
        part = restore_randomization(archive, env_ids=case['env_ids'][rows], **config)
        _check(part, current, rows)
        _check(_advance(case, part, np.ones(len(rows), bool)), expected, rows)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('reject', [False, True])
def test_uncommitted_draw(dtype, reject):
    case, config = _inputs(dtype, 129)
    if reject:
        case['ranges']['mass_scale'][1] = [-1, 1]
    selected = np.ones(129, bool)
    first = randomize_step(**dict(case, selected=selected, apply=selected))
    second = _advance(case, first, selected, selected if reject else ~selected)
    retained = first['applied'] & ~second['applied']
    assert retained.any() and np.all(second['bad'][retained] == reject)
    restored = restore_randomization(save_randomization(second, **config), **config)
    _check(restored, second)
    assert np.all(restored['mass_scale'][retained, 1] != first['mass_scale'][retained, 1])
    for name in (*MATERIAL, *INERTIA):
        assert restored[name][retained].tobytes() == first[name][retained].tobytes()


@pytest.mark.parametrize('indices', [[], [6], [5, 0, 3], [3, 4, 1, 2, 6, 0, 5]])
def test_partial_by_identity(indices):
    case, config = _inputs()
    old = randomize_step(**case)
    archive = save_randomization(old, **config)
    order = np.array([3, 0, 5, 2, 4, 6, 1])
    newer = randomize_step(**dict(case, episodes=case['episodes'] + 1, selected=np.ones(7, bool)))
    target = {name: value[order] for name, value in newer.items()}
    requested = case['env_ids'][indices]
    result = restore_randomization(archive, **config, current=target, env_ids=requested)
    assert tuple(result) == STATE
    _check(target, newer, order)
    for name in STATE:
        expected = newer[name].copy()
        expected[indices] = old[name][indices]
        assert result[name].tobytes() == expected[order].tobytes(), name
        assert not np.shares_memory(result[name], target[name])
    for record in (old, newer):
        expected = _advance(case, record, np.ones(7, bool))
        actual = _advance(case, result, np.ones(7, bool))
        mask = np.isin(order, indices) == (record is old)
        _check({name: value[mask] for name, value in actual.items()}, expected, order[mask])


def test_independent_storage():
    case, config = _inputs()
    current = randomize_step(**case)
    archive = save_randomization(current, **config)
    restored = restore_randomization(archive, **config)
    for name in STATE:
        current[name].fill(0)
        restored[name].fill(0)
    _check(restore_randomization(archive, **config), randomize_step(**case))


@pytest.mark.parametrize(('group', 'field'), [
    ('ranges', 'shape_scale'), ('ranges', 'material_offset'), ('material', 'group'),
    ('material', 'geom_solref'), ('material', 'min_timeconst'), ('inertia', 'fixed'),
    ('inertia', 'reference'), ('inertia', 'body_mass'), ('inertia', 'body_inertia'),
])
def test_configuration_mismatch(group, field):
    case, config = _inputs()
    config['inertia']['fixed'] = np.zeros(2, bool)
    config['material']['min_timeconst'] = np.array(0., np.float32)
    archive = save_randomization(randomize_step(**case), **config)
    value = config[group][field]
    value.flat[-1] = 1 - value.flat[-1] if field in ('fixed', 'group') else value.flat[-1] + 1
    with pytest.raises(ValueError, match=field):
        restore_randomization(archive, **config)


@pytest.mark.parametrize('ids', [[1], [-1], [2**32], [1.5], [0xffffffff - 7001] * 2])
def test_invalid_requests(ids):
    case, config = _inputs()
    archive = save_randomization(randomize_step(**case), **config)
    with pytest.raises(ValueError):
        restore_randomization(archive, **config, env_ids=ids)


@pytest.mark.parametrize('field', ['counts', 'history_start', 'words', 'env_ids', 'body_mass', 'history_valid'])
def test_wrong_dtype(field):
    case, config = _inputs()
    current = randomize_step(**case)
    archive = save_randomization(current, **config)
    for record, operation in [(current, save_randomization), (archive, restore_randomization)]:
        record[field] = record[field].astype(np.float64)
        with pytest.raises(ValueError, match=field):
            operation(record, **config)


@pytest.mark.parametrize('field', ['counts', 'env_ids', 'words', 'reference_inertia', 'channel', 'seed'])
def test_reject_corruption(field):
    case, config = _inputs()
    target = randomize_step(**case)
    archive = save_randomization(target, **config)
    if field == 'counts':
        archive[field][0, 0] += WIDTH
    elif field == 'env_ids':
        archive[field][0] = archive[field][1]
    elif field == 'words':
        archive[field] = archive[field][:, :-1]
    elif field in ('channel', 'seed'):
        archive[field] ^= 1
    else:
        del archive[field]
    with pytest.raises(ValueError):
        restore_randomization(archive, **config, current=target)
    _check(target, randomize_step(**case))
