import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.slots.capped_contact_import.reference import capped_contact_import
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from tests.support.contact.fixed_contact_to_dense_record import _check, fixed_contact_to_dense_record
from neuron_sim.contact.slots.uncapped_contact_import import uncapped_contact_import
from tests.contact.hfield.test_contact_group_slot_map import _group
from tests.contact.slots.test_capped_contact_import import _model
from tests.contact.slots.test_contact_import_frame import FIELDS
from tests.contact.slots.test_mixed_group_forward_records import _frame


def _retained(rows, dim, slot_geom, dtype):
    capped = np.flatnonzero(rows['dim'] == dim)
    ranked = capped[np.argsort(rows['dist'][capped], kind='stable')]
    keep = ranked[:len(slot_geom)].copy()
    if dtype == np.float32 and len(keep) < len(ranked):
        cutoff = rows['dist'][keep[-1]]
        tied = ranked[np.abs(rows['dist'][ranked] - cutoff) <= 16 * np.finfo(dtype).eps * abs(cutoff)]
        if len(tied) > 1:
            selected = [row for row in tied if np.any(np.all(slot_geom == rows['geom'][row], axis=1))]
            tied_positions = np.isin(keep, tied)
            assert len(selected) == tied_positions.sum()
            keep[tied_positions] = selected
    return np.sort(np.r_[np.flatnonzero(rows['dim'] != dim), keep])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed,capped', [(1, 3), (3, 1)], ids=['fixed-first', 'capped-first'])
@pytest.mark.parametrize('nenv', [1, 2], ids=['single', 'mixed'])
def test_mixed_group_export(monkeypatch, dtype, fixed, capped, nenv):
    from tests.support.mujoco_reference import mjref

    mjm = _model()
    mjm.pair_dim[:] = (fixed, capped, capped, fixed, capped)
    mjm.jnt_axis[4] = (-1, 0, 0)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    candidate = {key: entries[0][1] for key, entries in layout.candidates.items()}
    fixed_slots = np.flatnonzero(layout.contact_dim == fixed)
    capped_slots = np.flatnonzero(layout.contact_dim == capped)
    assert len(fixed_slots) == len(capped_slots) == 2
    data = loader.make_data(model, nenv, dtype)
    previous = None
    stationary = (1.08, 1.5, 1.18, 1.5, 1.03)
    for pose in ((1.5, 1.03, 1.18, 1.08, 1.10), (1.5, 1.10, 1.03, 1.08, 1.10)):
        sources, packed, points = _frame(mjm, model, (pose, stationary)[:nenv], dtype, candidate)
        snapshots = [{field: getattr(source.contact, field).copy() for field in FIELDS} for source in sources]
        data, address = uncapped_contact_import(data, layout, fixed, points, packed)
        data, address = capped_contact_import(data, packed, capped_slots[0], len(capped_slots), capped, address)
        groups = [_group(layout, sources, data, dim, fixed) for dim in (fixed, capped)]
        maps = contact_group_slot_map([source.ncon for source in sources], layout.ncon_max, groups)
        actual = fixed_contact_to_dense_record(data, address, *maps)
        for env, (records, rows) in enumerate(zip(actual, snapshots, strict=True)):
            fixed_row, = np.flatnonzero(rows['dim'] == fixed)
            expect_slots = np.full(2, -1)
            expect_slots[1 - env] = candidate[*rows['geom'][fixed_row], fixed]
            np.testing.assert_array_equal(data.contact_cand[env, fixed_slots], expect_slots)
            keep = _retained(rows, capped, data.contact_geom[env, capped_slots], dtype)
            assert len(keep) == 3 and len(rows['dim']) - len(keep) == int(env == 0)
            _check(records, rows, keep, dtype)
        current = set(map(tuple, actual[0]['contact_geom'][actual[0]['contact_dim'] == capped]))
        if previous is not None:
            assert current != previous
        previous = current
