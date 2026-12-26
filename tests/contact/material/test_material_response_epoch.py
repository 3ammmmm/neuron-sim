"""Independent material incidence and commit checks for material response epochs."""

import numpy as np
import pytest

from tests.support.contact.material_response_epoch import MaterialResponseEpoch
from neuron_sim.io.randomization.randomize_step.static import MATERIAL
from neuron_sim.io.randomization.randomize_step.reference import randomize_step
from tests.io.randomization.test_randomized_contact_material_reference import randomized_contact_case, randomized_contact_trace
from tests.io.randomization.test_randomize_step import _case

PAIRS = np.array([[2, 0], [1, 2], [1, 3], [3, 4], [0, 2], [-1, -1]], np.int32)
equal = np.testing.assert_array_equal


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('size', [0, 1, 7, 129])
@pytest.mark.parametrize('groups', [(0,), (1,), (0, 1)])
def test_incidence(dtype, size, groups):
    case = _case(dtype, size)
    material = case['material']
    for name in MATERIAL:
        material[name] = material[name][[0, 1, 2, 0, 1]]
    material['group'] = np.array([2, 1, 0, 2, 2])
    offsets = np.zeros((3, 10, 2), dtype)
    for group in groups:
        offsets[group, 0] = .125
    case['ranges']['material_offset'] = offsets
    case['apply'] = np.arange(size) % 4 == 0
    case['selected'] |= case['apply']
    epochs = MaterialResponseEpoch(case['env_ids'], material)
    cold, old = epochs.select(PAIRS)
    equal(cold, np.tile([True] * 5 + [False], (size, 1)))
    result = randomize_step(**case)
    epochs.update({key: value[::-1] for key, value in result.items()})
    refresh, proposed = epochs.select(PAIRS[:, ::-1], old)
    expected = np.zeros((size, len(PAIRS)), bool)
    versions = np.zeros((size, len(PAIRS), 2), np.int64)
    versions[:, -1] = -1
    for row in range(0, size, 4):
        changed = {2 - group for group in groups}
        for slot, pair in enumerate(PAIRS[:-1]):
            expected[row, slot] = bool(changed.intersection(pair))
            versions[row, slot] = [identity in changed for identity in sorted(pair)]
    equal(refresh, expected, strict=True)
    equal(proposed[..., 4:], versions, strict=True)
    epochs.update(result)
    equal(epochs.select(PAIRS, old)[0], expected)
    assert not epochs.select(PAIRS, proposed)[0].any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_joint_trace(dtype):
    case = randomized_contact_case(129, dtype)
    ids = case['source']['env_ids']
    base = {name: getattr(case['model'], name) for name in MATERIAL}
    epochs = MaterialResponseEpoch(ids, base, geom_material=np.zeros((2, 2), dtype))
    cached = None
    for index, frame in enumerate(randomized_contact_trace(case)):
        if index == 4:
            values = np.split(frame['sides'], [3, 5], axis=-1)
            record = dict(zip(MATERIAL, values, strict=True), env_ids=ids, applied=np.ones(len(ids), bool))
            epochs.update(record, geom_material=frame['bounce'])
        else:
            for side, record in enumerate(frame['records']):
                epochs.update(record, geom_ids=[side], geom_material=frame['bounce'][:, side:side + 1])
        result = frame['result']
        refresh, cached = epochs.select(result['contact_geom'], cached, pair_id=result['pair_id'])
        changed = case['selections'][index].any(axis=1) | (index == 4)
        equal(refresh[:, 0], case['active'] & changed, strict=True)


@pytest.mark.parametrize('field,column', [('geom_friction', 2), ('geom_solref', 1), ('geom_solimp', 4),
                                          ('geom_material', 0), ('geom_material', 1)])
def test_pending_then_commit(field, column):
    case = _case(size=1)
    bounce = np.zeros((3, 2))
    epochs = MaterialResponseEpoch(case['env_ids'], case['material'], geom_material=bounce)
    pairs = [[0, 1], [2, 1], [2, 0]]
    _, cached = epochs.select(pairs)
    pending = {name: case['material'][name].copy() for name in MATERIAL}
    pending['geom_material'] = bounce
    pending[field][1, column] += .125
    pending.update(env_ids=case['env_ids'], applied=np.array([False]))
    epochs.update(pending, geom_material=bounce)
    assert not epochs.select(pairs, cached)[0].any()
    pending['applied'][:] = True
    epochs.update(pending, geom_material=bounce)
    equal(epochs.select(pairs, cached)[0], [[True, True, False]])


def test_rejected_and_draw_only():
    case = _case(size=7)
    epochs = MaterialResponseEpoch(case['env_ids'], case['material'])
    pairs = [[0, 1], [1, 2]]
    _, cached = epochs.select(pairs)
    case['ranges']['mass_scale'][1] = -1
    record = randomize_step(**case)
    equal(record['bad'], case['apply'])
    assert np.any(record['counts'] != case['counts'])
    epochs.update(record)
    assert not epochs.select(pairs, cached)[0].any()


def test_reset_and_environment_identity():
    case = _case(size=7)
    ids = case['env_ids']
    epochs = MaterialResponseEpoch(ids, case['material'])
    pairs = [[0, 1], [2, 1]]
    _, initial = epochs.select(pairs)
    assert epochs.select(pairs, initial[:1], env_ids=ids[1:2])[0].all()
    epochs.update(randomize_step(**case))
    _, before = epochs.select(pairs)
    epochs.reset(ids[:2])
    mask, after = epochs.select(pairs, before)
    equal(mask, np.repeat((np.arange(7) < 2)[:, None], 2, axis=1))
    equal(after[:2, :, 4:], before[:2, :, 4:] + 1)
    assert epochs.select(pairs, initial[:2], env_ids=ids[:2])[0].all()
    epochs.update(dict(case['material'], env_ids=ids[:2], applied=np.ones(2, bool)))
    assert not epochs.select(pairs, after)[0].any()
    epochs.reset(ids[:1])
    assert epochs.select(pairs, after[:1], env_ids=ids[:1])[0].all()


def test_partial_publication_and_return_to_baseline():
    case = _case(size=1)
    epochs = MaterialResponseEpoch(case['env_ids'], case['material'])
    pairs = [[0, 1], [2, 1]]
    _, original = epochs.select(pairs)
    record = randomize_step(**case)
    epochs.update(record)
    mask, next_stamp = epochs.select(pairs, original)
    assert mask.all()
    partial = original.copy()
    partial[:, 0] = next_stamp[:, 0]
    equal(epochs.select(pairs, partial)[0], [[False, True]])
    epochs.update(dict(record, **case['material']))
    mask, restored = epochs.select(pairs, original)
    assert mask.all()
    equal(restored[..., 4:], 2)


def test_failed_batch_is_atomic():
    case = _case(size=7)
    epochs = MaterialResponseEpoch(case['env_ids'], case['material'])
    pairs = [[0, 1], [2, 1]]
    _, cached = epochs.select(pairs)
    record = randomize_step(**case)
    record['geom_solimp'][-1, 1, 4] = np.nan
    with pytest.raises(ValueError, match='committed'):
        epochs.update(record)
    assert not epochs.select(pairs, cached)[0].any()
    with pytest.raises(ValueError, match='unique'):
        epochs.update(record, geom_ids=[1, 1, 2])
    with pytest.raises(ValueError, match='unknown'):
        epochs.reset([0])
    assert not epochs.select(pairs, cached)[0].any()


def test_identity_changes_at_equal_versions():
    case = _case(size=1)
    epochs = MaterialResponseEpoch(case['env_ids'], case['material'])
    _, cached = epochs.select([[0, 1], [1, 2], [0, 2], [-1, -1]], pair_id=[-1, 0, 1, -1])
    mask, stamps = epochs.select([[0, 2], [2, 1], [-1, -1], [1, 0]], cached, pair_id=[-1, 1, -1, -1])
    equal(mask, [[True, True, False, True]])
    equal(stamps[0, 2], -1)
    assert epochs.select(np.empty((0, 2), int))[0].shape == (1, 0)


@pytest.mark.parametrize('pair', [[-1, 1], [0, 3], [-2, -2], [0., 1.]])
def test_invalid_identity(pair):
    case = _case(size=1)
    epochs = MaterialResponseEpoch(case['env_ids'], case['material'])
    with pytest.raises(ValueError, match='contact_geom'):
        epochs.select([pair])
