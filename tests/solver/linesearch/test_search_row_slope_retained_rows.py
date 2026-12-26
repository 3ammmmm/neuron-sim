"""Row slopes over the sparse constraint rows a capped contact frame keeps, against the C Jacobian product."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope
from tests.contact.hfield.test_contact_group_slot_map import _group
from tests.contact.slots.test_capped_contact_import_behaviour import _retained
from tests.contact.slots.test_fixed_slot_force_span import CAPPED, _scene
from tests.contact.slots.test_mixed_group_forward_records import _frame
from tests.solver.linesearch.test_search_row_slope import jac_vec
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from tests.support.contact.contact_row_identity import contact_row_identity
from tests.support.contact.fixed_contact_to_dense_record import CONTACT, fixed_contact_to_dense_record

FIXED = 1


def _check_contacts(mjm, source, records, exported, geom, dtype):
    from tests.support.mujoco_reference import metrics

    keep = _retained(records, CAPPED, geom, dtype)
    np.testing.assert_array_equal(exported['contact_geom'], source.contact.geom[keep])
    np.testing.assert_array_equal(exported['efc_address'], source.contact.efc_address[keep])
    expected = {name: values[keep] for name, values in records.items()}
    got = {name: values[None] for name, values in exported.items()}
    replay = None
    if dtype == np.float32:
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, records)]
    match = metrics.match_contacts(mjm, [expected], got, 'contact_assemble', metrics.Tolerances.load(),
                                   np.dtype(dtype).name, dtype, pointwise=True, replay=replay)
    assert all(item.ok for item in match.results), [item.line() for item in match.results if not item.ok]
    assert match.count == len(keep)
    return keep


def _scatter(source, identities, spans, constraints, matrix, active):
    active.fill(False)
    destinations = []
    for row, (kind, owner) in enumerate(zip(source.efc_type, identities, strict=True)):
        if kind < CONTACT:
            dest = constraints.starts[kind, owner]
        elif owner < 0:
            continue
        else:
            start, stop = spans[owner]
            assert start <= row < stop
            dest = constraints.contact_efc_address[owner] + row - start
        assert not active[dest]
        assert (constraints.efc_type[dest], constraints.efc_id[dest]) == (kind, owner)
        active[dest] = True
        destinations.append(dest)
        offset = source.efc_J_rowadr[row]
        entries = slice(offset, offset + source.efc_J_rownnz[row])
        matrix[dest].fill(0)
        matrix[dest, source.efc_J_colind[entries]] = source.efc_J[entries]
    return destinations


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone,nenv', [('pyramidal', 1), ('elliptic', 2)])
@pytest.mark.parametrize('count,first,second', [
    (2, (2, 6, 12, 12), (12, 5, 1, 12)),
    (3, (6, 1, 12, 4), (1, 12, 3, 5)),
    (4, (7, 2, 5, 1), (1, 6, 6, 2)),
], ids=['under', 'full', 'cut'])
def test_retained_sparse_product(monkeypatch, dtype, cone, nenv, count, first, second):
    """Row slopes over retained sparse contact rows equal the untruncated C Jacobian product."""
    mjm, _, layout, candidate = _scene(monkeypatch, dtype, cone, FIXED)
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    model = loader.put_model(mjm).cast(dtype)
    constraints = make_constraint_layout(model)
    capped = np.flatnonzero(layout.contact_dim == CAPPED)
    assert len(capped) == 3
    data = loader.make_data(model, nenv, dtype)
    search = np.arange(1, nenv * model.nv + 1, dtype=dtype).reshape(nenv, model.nv)
    search[:, ::2] *= -1
    previous = None
    for depths, left, right in ((first, 12, 3), (second, 3, 12)):
        heights = np.array([[left, *depths[:2], 4, depths[2], right, depths[3]], [12] * 7])
        sources, packed, points = _frame(mjm, model, 1 + heights[:nenv] / 32, dtype, candidate)
        assert np.count_nonzero(sources[0].contact.dim == CAPPED) == count
        types = np.full((nenv, max(src.nefc for src in sources)), -1, dtype=np.int32)
        ids = np.full_like(types, -1)
        for env, source in enumerate(sources):
            types[env, :source.nefc] = source.efc_type
            ids[env, :source.nefc] = source.efc_id
        data, address, owners = contact_row_identity(data, layout, FIXED, CAPPED, points, packed, types, ids)
        groups = [_group(layout, sources, data, dim, FIXED) for dim in (FIXED, CAPPED)]
        forward, reverse = contact_group_slot_map([src.ncon for src in sources], layout.ncon_max, groups)
        exported = fixed_contact_to_dense_record(data, address, forward, reverse)
        restored = contact_row_id_exchange(types, owners, forward)
        np.testing.assert_array_equal(forward >= 0, data.contact_cand >= 0)
        spans = fixed_slot_force_span(data.contact_dim, address, data.contact_cand >= 0, model.opt.cone)
        destinations, expected = [], []
        for env, source in enumerate(sources):
            keep = _check_contacts(mjm, source, packed[env], exported[env], data.contact_geom[env, capped], dtype)
            np.testing.assert_array_equal(np.flatnonzero(reverse[env] >= 0), keep)
            assert data.ncon[env] == len(keep)
            for record in keep:
                slot = reverse[env, record]
                assert forward[env, slot] == record
                rows = np.flatnonzero((source.efc_type >= CONTACT) & (source.efc_id == record))
                np.testing.assert_array_equal(np.arange(*spans[env, slot]), rows)
                np.testing.assert_array_equal(owners[env, rows], slot)
            contact = source.efc_type >= CONTACT
            np.testing.assert_array_equal(source.efc_id[~contact], [0, 2])
            selected = ~contact | np.isin(source.efc_id, keep)
            current = owners[env, :source.nefc]
            np.testing.assert_array_equal(current[~selected], -1)
            np.testing.assert_array_equal(restored[env, :source.nefc], np.where(selected, source.efc_id, -1))
            assert source.efc_J_rownnz.sum() < source.nefc * model.nv
            destinations.append(_scatter(source, current, spans[env], constraints,
                                         data.efc_J[env], data.efc_active[env]))
            assert data.efc_active[env].sum() == selected.sum()
            full = jac_vec(mjm, source, search[env])
            expected.append(full[selected])
            if not selected.all():
                dropped = full[~selected]
                assert dropped[0] != 0 and dropped[0] not in full[contact & selected]
                assert not np.array_equal(full[:selected.sum()], full[selected])

        slopes = search_row_slope(data.efc_J, data.efc_active, search)
        assert slopes.dtype == dtype and slopes.shape == data.efc_active.shape
        np.testing.assert_array_equal(slopes[~data.efc_active], 0)
        for env, rows in enumerate(destinations):
            np.testing.assert_array_equal(slopes[env, rows], expected[env])
        starts = constraints.contact_efc_address[capped[:min(count, len(capped))]]
        if previous is not None:
            assert np.any(previous != slopes[0, starts])
        previous = slopes[0, starts].copy()
