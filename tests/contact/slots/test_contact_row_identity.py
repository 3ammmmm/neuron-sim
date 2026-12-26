import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from tests.support.contact.contact_row_identity import contact_row_identity
from tests.contact.slots.test_contact_batch_import import build_case
from tests.contact.slots.test_capped_contact_import import FIELDS, _model
from tests.contact.slots.test_mixed_group_forward_records import _check_slots, _frame


def _check_rows(source, data, env, actual):
    contact = source.efc_type >= int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
    expected = source.efc_id.copy()
    np.testing.assert_array_equal(expected[~contact], [0, 2])
    occupied = data.contact_cand[env] >= 0
    retained = set()
    for record, pair in enumerate(source.contact.geom):
        rows = contact & (source.efc_id == record)
        assert rows.any()
        slots = np.flatnonzero(occupied & np.all(data.contact_geom[env] == pair, axis=1))
        assert len(slots) <= 1
        expected[rows] = slots[0] if slots.size else -1
        if slots.size:
            retained.add(tuple(pair))
    testing.assert_fields({'efc_id': actual}, {'efc_id': expected}, 'constraint_assemble', dtype=data.dtype)
    return retained


def _setup(monkeypatch, dtype, fixed_dim, capped_dim):
    from tests.support.mujoco_reference import mjref

    mjm = _model()
    mjm.pair_dim[:] = (fixed_dim, capped_dim, capped_dim, fixed_dim, capped_dim)
    mjm.dof_frictionloss[[0, 2]] = .5
    mjm.jnt_axis[4] = (-1, 0, 0)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    candidate = {key: start for key, ((_, start, width),) in layout.candidates.items() if width == 1}
    return mjm, model, layout, candidate


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed_dim,capped_dim', [(3, 1), (1, 3)], ids=['capped-first', 'fixed-first'])
@pytest.mark.parametrize('tie', [False, True], ids=['exchange', 'cutoff-tie'])
def test_current_frame_rows(monkeypatch, dtype, fixed_dim, capped_dim, tie):
    mjm, model, layout, candidate = _setup(monkeypatch, dtype, fixed_dim, capped_dim)
    data = loader.make_data(model, 2, dtype)

    stationary = (1.5, 1.18, 1.10, 1.08, 1.03)
    previous = None
    for moving in [(1.5, 1.03, 1.18, 1.08, 1.10), (1.5, 1.10, 1.03, 1.08, 1.10 if tie else 1.18)]:
        sources, packed, candidates = _frame(mjm, model, (moving, stationary), dtype, candidate)
        types = np.stack([source.efc_type for source in sources])
        ids = np.stack([source.efc_id for source in sources])
        before = data
        data, address, actual = contact_row_identity(before, layout, fixed_dim, capped_dim, candidates,
                                                    packed, types, ids)
        kept = []
        for env, source in enumerate(sources):
            assert sum(source.contact.dim == capped_dim) == 3
            assert sum(source.contact.dim == fixed_dim) == 1
            assert data.ncon[env] == 3 and layout.ncon_max == 4
            _check_slots(source, env, layout, fixed_dim, candidate, before, data, address)
            kept.append(_check_rows(source, data, env, actual[env]))
        if previous is not None:
            old_kept, old_ids = previous
            assert kept[0] != old_kept[0] and kept[1] == old_kept[1]
            np.testing.assert_array_equal(actual[1], old_ids[1])
        previous = kept, actual.copy()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_full_then_empty(monkeypatch, dtype):
    mjm, model, layout, candidate = _setup(monkeypatch, dtype, 1, 3)
    data = loader.make_data(model, 1, dtype)
    for height, count in [(1.1, layout.ncon_max), (1.5, 0)]:
        (source,), packed, candidates = _frame(mjm, model, [(height,) * 5], dtype, candidate)
        before = data
        data, address, actual = contact_row_identity(before, layout, 1, 3, candidates, packed,
                                                    source.efc_type[None], source.efc_id[None])
        assert data.ncon[0] == count
        _check_slots(source, 0, layout, 1, candidate, before, data, address)
        _check_rows(source, data, 0, actual[0])


def _slots(source, fixed, layout, candidate, data, env):
    contacts = source.contact
    slots = np.full(source.ncon, -1, dtype=np.int32)
    fixed_slots = np.flatnonzero(layout.contact_dim == fixed)
    for record in np.flatnonzero(contacts.dim == fixed):
        slots[record] = fixed_slots[candidate[*contacts.geom[record], fixed]]

    ranked = sorted(np.flatnonzero(contacts.dim != fixed), key=contacts.dist.__getitem__)
    capped_slots = np.flatnonzero(layout.contact_dim != fixed)
    assert len(ranked) == len(capped_slots) + 1
    for slot, record in zip(capped_slots, ranked, strict=False):
        if data.dtype == np.float32:
            depth = contacts.dist[record]
            band = 16 * np.finfo(np.float32).eps * abs(depth)
            record, = [other for other in ranked if abs(contacts.dist[other] - depth) <= band
                       and np.array_equal(contacts.geom[other], data.contact_geom[env, slot])]
        assert slots[record] == -1
        slots[record] = slot
    return slots


def _check_frame(mjm, sources, fixed, layout, candidate, data, address, ids):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    expected = []
    maps = np.full((len(sources), max(source.ncon for source in sources)), -1, dtype=np.int32)
    for env, source in enumerate(sources):
        slots = _slots(source, fixed, layout, candidate, data, env)
        maps[env, :source.ncon] = slots
        kept = np.flatnonzero(slots >= 0)
        active = slots[kept]
        records = mjref.contacts(mjm, source)
        expected.append({name: values[kept] for name, values in records.items()})
        assert data.ncon[env] == len(kept)
        np.testing.assert_array_equal(data.contact_geom[env, active], source.contact.geom[kept])
        want_cand = np.full(layout.ncon_max, -1)
        want_cand[active] = [candidate[*records['geom'][record], records['dim'][record]] for record in kept]
        np.testing.assert_array_equal(data.contact_cand[env], want_cand)
        want_address = np.full(layout.ncon_max, -1)
        want_address[active] = source.contact.efc_address[kept]
        np.testing.assert_array_equal(address[env], want_address)
        holes = want_cand < 0
        np.testing.assert_array_equal(data.contact_dist[env, holes], CONTACT_INACTIVE_DIST)
        for field in (data.contact_pos, data.contact_frame, data.contact_includemargin):
            np.testing.assert_array_equal(field[env, holes], 0)

        contact = source.efc_type >= int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
        want = source.efc_id.copy()
        np.testing.assert_array_equal(want[~contact], [0, 2])
        np.testing.assert_array_equal(np.unique(want[contact]), np.arange(source.ncon))
        want[contact] = slots[want[contact]]
        np.testing.assert_array_equal(ids[env, :source.nefc], want, err_msg=f'efc_id env={env}')
        np.testing.assert_array_equal(ids[env, source.nefc:], -1)

    got = {'contact_' + field: getattr(data, 'contact_' + field) for field in (*FIELDS, 'cand')}
    match = metrics.match_contacts(mjm, expected, got, 'contact_assemble', metrics.Tolerances.load(),
                                   data.dtype.name, data.dtype, params=True)
    for check in match.results:
        assert check.ok, check.line()
    return maps, dict(got, ncon=data.ncon, contact_efc_address=address, efc_id=ids)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed,capped', [(1, 3), (3, 1)])
@pytest.mark.parametrize('scenario', ['disappear', 'reappear', 'move'])
def test_tail_reimport(monkeypatch, dtype, fixed, capped, scenario):
    model, layout, original, _, _ = build_case(dtype, fixed, capped)
    mjm = original[0].model
    candidate = {key: index for index, key in enumerate(zip(mjm.pair_geom1, mjm.pair_geom2, mjm.pair_dim, strict=True))}
    prefix = [source.qpos.copy() for source in original[:128]]
    present = original[128].qpos.copy()
    absent = present.copy()
    absent[0] = 1.5
    moved = original[129].qpos.copy()
    moved[2:] = (1.16, 1.05, 1.16)
    tails = {'disappear': (present, absent), 'reappear': (absent, present), 'move': (present, moved)}
    data = loader.make_data(model, 129, dtype)
    for step, tail in enumerate(tails[scenario]):
        sources, packed, candidates = _frame(mjm, model, [*prefix, tail], dtype, candidate)
        types = np.full((129, max(source.nefc for source in sources)), -1, dtype=np.int32)
        raw = np.full_like(types, -1)
        for env, source in enumerate(sources):
            types[env, :source.nefc] = source.efc_type
            raw[env, :source.nefc] = source.efc_id
        data, address, ids = contact_row_identity(data, layout, fixed, capped, candidates, packed, types, raw)
        maps, fields = _check_frame(mjm, sources, fixed, layout, candidate, data, address, ids)
        if step == 0:
            previous = {key: value.copy() for key, value in fields.items()}
            old_maps = maps
            continue
        for key, values in fields.items():
            np.testing.assert_array_equal(values[:-1], previous[key][:-1], err_msg=key)
        old_active = previous['contact_cand'][-1] >= 0
        active = data.contact_cand[-1] >= 0
        retired = np.flatnonzero(old_active & ~active)
        added = np.flatnonzero(active & ~old_active)
        changes = {'disappear': (1, 0), 'reappear': (0, 1), 'move': (1, 1)}
        assert (retired.size, added.size) == changes[scenario]
        rows = types[-1] >= int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
        assert not np.isin(ids[-1, rows], retired).any()
        stale = contact_row_id_exchange(types, raw, old_maps)
        np.testing.assert_array_equal(stale[:-1], ids[:-1])
        wrong = rows & (stale[-1] != ids[-1])
        assert np.any(wrong & (ids[-1] >= 0))
        if scenario == 'move':
            assert np.any(wrong & (ids[-1] >= 0) & np.isin(stale[-1], np.flatnonzero(active)))
