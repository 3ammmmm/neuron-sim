import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.contact.slots import uncapped_contact_import as importer
from tests.support.contact.fixed_contact_to_dense_record import fixed_contact_to_dense_record
from tests.contact.slots.test_uncapped_contact_import import _frame, _scene
from tests.contact.slots.test_contact_import_frame import FIELDS
from tests.contact.slots.test_mixed_width_slot_map import POSE


@pytest.fixture
def frame_maps(monkeypatch):
    generated = []
    build = importer.mixed_width_slot_map

    def capture(*args):
        record_to_slot, slot_to_record = build(*args)
        generated.append((slot_to_record, record_to_slot))
        return record_to_slot, slot_to_record

    monkeypatch.setattr(importer, 'mixed_width_slot_map', capture)
    return generated


def _check(records, source, dtype, edited=None, order=slice(None)):
    expected = {('contact_' + field if field != 'efc_address' else field): getattr(source.contact, field)[order].copy()
                for field in FIELDS}
    expected['contact_frame'] = expected['contact_frame'].reshape(-1, 3, 3)
    if edited is not None:
        expected['contact_pos'][edited, 1] += .5
    assert records.keys() == expected.keys()
    testing.assert_fields(records, expected, 'contact_assemble', dtype=dtype)


def _targets(mjm, source, state, slot, dtype):
    pair = ('ball', 'cyl') if slot == 2 else ('cap', 'box')
    geom = [mjm.geom(name).id for name in pair]
    rows = np.flatnonzero(np.all(source.contact.geom == geom, axis=1))
    if slot == 2:
        assert len(rows) == 1
        return rows
    assert slot == 0 and len(rows) == 2
    if state == 'tie':
        for field in ('pos', 'dist', 'frame'):
            np.testing.assert_array_equal(*getattr(source.contact, field)[rows])
        return rows if dtype == np.float32 else rows[:1]
    xpos = source.contact.pos[rows, 0]
    assert xpos[0] != xpos[1]
    return rows[[xpos.argmin()]]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('first', 'second', 'slot'), [
    (('two',), ('one',), 2),
    (('one', 'two', 'empty'), ('two', 'empty', 'one'), 0),
    (('empty',), ('tie',), 0),
    (('two',), ('shifted',), 0),
], ids=['middle-hole', 'reactivate', 'tied', 'stale-witness'])
def test_uncapped_reverse(monkeypatch, frame_maps, dtype, first, second, slot):
    mjm, model, layout, data = _scene(monkeypatch, dtype, len(first))
    from tests.support.mujoco_reference import mjref

    monkeypatch.setitem(POSE, 'shifted', (.025, *POSE['two'][1:]))
    for step, states in enumerate((first, second)):
        candidates, packed, sources = _frame(mjm, model, states, dtype)
        shuffled = second == ('shifted',) and step == 0
        if not shuffled:
            packed = [mjref.contacts(mjm, source) for source in sources]
        data, address = importer.uncapped_contact_import(data, layout, 3, candidates, packed)
        assert len(frame_maps) == step + 1
        original = fixed_contact_to_dense_record(data, address, *frame_maps[step])
        for records, source in zip(original, sources, strict=True):
            order = slice(None)
            if shuffled:
                cap = np.flatnonzero(source.contact.geom1 == mjm.geom('cap').id)
                ball = np.flatnonzero(source.contact.geom1 == mjm.geom('ball').id)
                order = np.r_[cap[np.argsort(-source.contact.pos[cap, 0])], ball]
            _check(records, source, dtype, order=order)

    assert data.contact_cand[0, slot] >= 0
    pos = data.contact_pos.copy()
    pos[0, slot, 1] += .5
    changed = data.replace(contact_pos=pos)
    actual = fixed_contact_to_dense_record(changed, address, *frame_maps[1])
    targets = _targets(mjm, sources[0], second[0], slot, dtype)
    for env, (records, before, source) in enumerate(zip(actual, original, sources, strict=True)):
        edits = np.argwhere(records['contact_pos'] != before['contact_pos'])
        if env == 0:
            assert edits.shape == (1, 2)
            row, axis = edits[0]
            assert row in targets and axis == 1
        else:
            assert not edits.size
        _check(records, source, dtype, row if env == 0 else None)
        for field in before.keys() - {'contact_pos'}:
            np.testing.assert_array_equal(records[field], before[field])

    if second == ('shifted',):
        stale, = fixed_contact_to_dense_record(changed, address, *frame_maps[0])
        wrong_rows = np.flatnonzero(stale['contact_pos'][:, 1] != sources[0].contact.pos[:, 1])
        assert len(wrong_rows) == 1 and wrong_rows[0] not in targets
        with pytest.raises(AssertionError, match='contact_pos'):
            _check(stale, sources[0], dtype, targets[0])
