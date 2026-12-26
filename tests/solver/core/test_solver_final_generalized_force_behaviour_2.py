"""Reconstruct mixed-group forces in C row order across the 128-environment boundary."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.contact.contact_row_identity import contact_row_identity
from neuron_sim.solver.core.solver_final_generalized_force import final_generalized_force
from tests.contact.slots.test_capped_contact_import import _model
from tests.contact.slots.test_mixed_group_forward_records import _frame


def _case(dtype, fixed, capped, overflow):
    from tests.support.mujoco_reference import mjref

    mjm = _model()
    mjm.pair_dim[:] = [fixed, fixed, capped, capped, capped]
    mjm.dof_frictionloss[[0, 2]] = .5
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    candidate = {key: start for key, ((_, start, width),) in layout.candidates.items() if width == 1}
    last = 1.16 if overflow else 1.5
    poses = [(1.08, 1.5, 1.03 + env / 10000, 1.10, last) for env in range(129)]
    if overflow:
        poses[1] = (1.08, 1.5, 1.03, last, last)
    poses.append((1.5, 1.08, poses[-1][2], 1.20, last))
    return model, layout, _frame(mjm, model, poses, dtype, candidate)


def _reference(source, records, layout, fixed, data, env, address, table):
    from tests.support.mujoco_reference import metrics

    slots = np.flatnonzero(data.contact_cand[env] >= 0)
    assert len(slots) == data.ncon[env] == 3
    by_geom = {tuple(pair): index for index, pair in enumerate(source.contact.geom)}
    kept = np.array([by_geom[tuple(pair)] for pair in data.contact_geom[env, slots]])
    assert len(set(kept)) == len(slots)
    np.testing.assert_array_equal(data.contact_cand[env, slots], records['cand'][kept])
    np.testing.assert_array_equal(layout.contact_dim[slots], source.contact.dim[kept])
    fixed_slots = np.flatnonzero(layout.contact_dim == fixed)
    fixed_candidates = sorted(entries[0][1] for key, entries in layout.candidates.items() if key[2] == fixed)
    record, = np.flatnonzero(source.contact.dim == fixed)
    candidate = records['cand'][record]
    assert data.contact_cand[env, fixed_slots[fixed_candidates.index(candidate)]] == candidate
    ranked = sorted(np.flatnonzero(source.contact.dim != fixed), key=source.contact.dist.__getitem__)
    selected = kept[layout.contact_dim[slots] != fixed]
    assert len(selected) == 2
    for actual, expected in zip(selected, ranked[:2], strict=True):
        if data.dtype == np.float32:
            depth = source.contact.dist[expected]
            assert abs(source.contact.dist[actual] - depth) <= 16 * np.finfo(np.float32).eps * abs(depth)
        else:
            assert actual == expected

    fields = ('geom', 'dim', 'dist', 'pos', 'frame', 'includemargin', 'friction', 'solref', 'solimp')
    got = {'contact_' + name: getattr(data, 'contact_' + name)[env:env + 1] for name in fields}
    expected = {name: values[kept] for name, values in records.items()}
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(source.model, source.geom_xpos, source.geom_xmat, records)]
    level = np.dtype(data.dtype).name
    match = metrics.match_contacts(source.model, [expected], got, 'contact_assemble', table, level, level,
                                   pointwise=True, replay=replay)
    assert all(item.ok for item in match.results), [item.line() for item in match.results if not item.ok]
    assert match.count == len(kept)

    first = np.full(layout.ncon_max, -1)
    first[slots] = source.contact.efc_address[kept]
    np.testing.assert_array_equal(address[env], first)
    mapping = np.full(source.ncon, -1)
    mapping[kept] = slots
    contact = source.efc_type >= int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
    ids = source.efc_id.copy()
    ids[contact] = mapping[ids[contact]]
    force = source.efc_force.copy()
    force[contact & ~np.isin(source.efc_id, kept)] = 0
    result = np.empty(source.model.nv)
    mujoco.mj_mulJacTVec(source.model, source, result, force)
    return ids, result


def _rebuild(batch, ids, dtype):
    jacobian = np.stack([source.efc_J.reshape(source.nefc, -1) for source in batch]).astype(dtype)
    force = np.stack([source.efc_force for source in batch]).astype(dtype)
    return {'qfrc_constraint': final_generalized_force(force, ids >= 0, jacobian)}


def _import(data, layout, fixed, capped, candidates, order, records, batch):
    return contact_row_identity(
        data, layout, fixed, capped, {name: values[order] for name, values in candidates.items()},
        records, np.stack([source.efc_type for source in batch]), np.stack([source.efc_id for source in batch]))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed,capped', [(1, 3), (3, 1)])
@pytest.mark.parametrize('overflow', [False, True], ids=['exact', 'cut'])
def test_mixed_row_force(monkeypatch, dtype, fixed, capped, overflow):
    from tests.support.mujoco_reference import metrics

    table = metrics.Tolerances.load()
    model, layout, (sources, packed, candidates) = _case(dtype, fixed, capped, overflow)
    data = loader.make_data(model, 129, dtype)
    for tail in (128, 129):
        order = [*range(128), tail]
        batch = [sources[index] for index in order]
        records = [packed[index] for index in order]
        data, address, ids = _import(data, layout, fixed, capped, candidates, order, records, batch)
        reference = [_reference(source, records[env], layout, fixed, data, env, address, table)
                     for env, source in enumerate(batch)]
        expected_ids, expected_force = map(np.stack, zip(*reference, strict=True))
        testing.assert_fields({'efc_id': ids}, {'efc_id': expected_ids}, 'forward', dtype=dtype)
        assert np.all(np.any(ids < 0, axis=1) == overflow)
        actual = _rebuild(batch, ids, dtype)
        testing.assert_fields(actual, {'qfrc_constraint': expected_force}, 'forward', dtype=dtype)
        force = actual['qfrc_constraint']
        single, first, single_ids = _import(loader.make_data(model, 1, dtype), layout, fixed, capped,
                                            candidates, [tail], records[-1:], batch[-1:])
        np.testing.assert_array_equal(single.contact_cand, data.contact_cand[-1:])
        np.testing.assert_array_equal(first, address[-1:])
        np.testing.assert_array_equal(single_ids, ids[-1:])
        np.testing.assert_array_equal(_rebuild(batch[-1:], single_ids, dtype)['qfrc_constraint'], force[-1:])
        if tail == 128:
            baseline = ids.copy(), force.copy()
            continue
        for old, new in zip(baseline, (ids, force), strict=True):
            np.testing.assert_array_equal(old[:128], new[:128])
            assert not np.array_equal(old[-1], new[-1])
        if overflow:
            assert np.any((ids[0] >= 0) & (ids[-1] < 0))
            for wrong in (ids[:1], batch[-1].efc_id[None, :]):
                bad = _rebuild(batch[-1:], wrong, dtype)
                with pytest.raises(AssertionError, match=r'^qfrc_constraint: .* > '):
                    testing.assert_fields(bad, {'qfrc_constraint': expected_force[-1:]}, 'forward', dtype=dtype)
