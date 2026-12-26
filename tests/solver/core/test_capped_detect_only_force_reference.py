"""A retained gap contact occupies capacity but owns no solver rows."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.contact.contact_row_identity import contact_row_identity
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from tests.support.contact.fixed_contact_to_dense_record import CONTACT, _check, fixed_contact_to_dense_record
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.solver.core.solver_final_generalized_force import final_generalized_force
from tests.contact.hfield.test_contact_group_slot_map import _group
from tests.contact.slots.test_capped_contact_import import _model
from tests.contact.slots.test_capped_contact_import_behaviour import _retained
from tests.contact.slots.test_contact_import_frame import FIELDS
from tests.contact.slots.test_mixed_group_forward_records import _frame


def _check_contacts(mjm, source, exported, capped, geom, dtype, table):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    records = mjref.contacts(mjm, source)
    capacity = int(mjm.numeric('max_contact_points').data[0])
    assert len(geom) == capacity < np.count_nonzero(records['dim'] == capped)
    keep = _retained(records, capped, geom, dtype)
    group = keep[records['dim'][keep] == capped]
    assert records['active'][group].sum() == 1 < len(group)
    _check(exported, {field: records[field] for field in FIELDS}, keep, dtype)
    expected = {name: values[keep] for name, values in records.items()}
    got = {name: values[None] for name, values in exported.items()}
    replay = None
    if dtype == np.float32:
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, records)]
    match = metrics.match_contacts(mjm, [expected], got, 'contact_assemble', table,
                                   np.dtype(dtype).name, dtype, pointwise=True, replay=replay)
    for result in match.results:
        assert result.ok, result.line()
    assert match.count == expected['active'].sum()
    return keep


def _check_force(mjm, source, model, data, address, slots, reverse, keep, constraints):
    contact = source.efc_type >= CONTACT
    selected = contact & np.isin(source.efc_id, keep)
    dropped = contact & ~selected
    assert np.any(source.efc_force[dropped])
    np.testing.assert_array_equal(slots[dropped], -1)
    np.testing.assert_array_equal(slots[selected], reverse[source.efc_id[selected]])
    spans = fixed_slot_force_span(data.contact_dim, address, data.contact_cand >= 0, model.opt.cone)[0]
    for record in keep:
        slot = reverse[record]
        assert slot >= 0
        rows = np.flatnonzero(contact & (source.efc_id == record))
        start, stop = spans[slot]
        if not rows.size:
            assert (start, stop) == (-1, -1)
            owned = (constraints.efc_type >= CONTACT) & (constraints.efc_id == slot)
            assert owned.any() and not data.efc_active[0, owned].any()
        else:
            np.testing.assert_array_equal(np.arange(start, stop), rows)

    rows = np.flatnonzero(contact & (slots >= 0))
    targets = slots[rows]
    dest = constraints.contact_efc_address[targets] + (rows - address[0, targets])
    np.testing.assert_array_equal(np.sort(dest), np.flatnonzero(data.efc_active[0]))
    testing.assert_fields({'efc_J': data.efc_J[0, dest]},
                          {'efc_J': source.efc_J.reshape(source.nefc, mjm.nv)[selected]},
                          'constraint_contact_pyramidal', dtype=data.dtype)
    data.efc_force.fill(np.nan)
    data.efc_force[0, dest] = source.efc_force[rows]
    actual = final_generalized_force(data.efc_force, data.efc_active, data.efc_J)
    expected = np.empty(mjm.nv)
    mujoco.mj_mulJacTVec(mjm, source, expected, np.where(selected, source.efc_force, 0))
    assert np.count_nonzero(expected) == 2

    def compare(force):
        testing.assert_fields({'qfrc_constraint': force}, {'qfrc_constraint': expected[None]},
                              'solve_cg@training', dtype=data.dtype)

    compare(actual)
    capped = source.contact.dim[np.flatnonzero(source.contact.efc_address < 0).item()]
    neighbor = selected & np.isin(source.efc_id, np.flatnonzero(source.contact.dim == capped))
    for extra in (neighbor, dropped):
        contribution = np.empty(mjm.nv)
        mujoco.mj_mulJacTVec(mjm, source, contribution, np.where(extra, source.efc_force, 0))
        with pytest.raises(AssertionError, match='qfrc_constraint'):
            compare(actual + contribution.astype(data.dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed,capped', [(3, 6), (6, 3)])
@pytest.mark.parametrize('gap_pair', [1, 4])
def test_capped_detect_only_force(monkeypatch, dtype, fixed, capped, gap_pair):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = _model()
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
    mjm.pair_dim[:] = (fixed, capped, capped, fixed, capped)
    mjm.pair_margin[[1, 2, 4]] = .15625
    mjm.pair_margin[gap_pair] = .015625
    mjm.pair_gap[gap_pair] = .125
    mjm.dof_frictionloss[[0, 2]] = .5
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    constraints = make_constraint_layout(model)
    candidate = {key: entries[0][1] for key, entries in layout.candidates.items()}
    data = loader.make_data(model, 1, dtype)
    table = metrics.Tolerances.load()
    retained = []
    for middle, outer in [(1.27, 1.36), (1.36, 1.32), (1.32, 1.32)]:
        pose = np.array([1.5, outer, middle, 1.08, outer])
        pose[gap_pair] = 1.29
        sources, packed, points = _frame(mjm, model, [pose], dtype, candidate)
        source, = sources
        data.cdof[0] = source.cdof
        data.subtree_com[0] = source.subtree_com
        data, address, slots = contact_row_identity(data, layout, fixed, capped, points, packed,
                                                    source.efc_type[None], source.efc_id[None])
        assert data.ncon[0] == source.ncon - 1
        assert data.overflow_count[0, flags.counter_index('contact_overflow')] == len(retained) + 1
        groups = [_group(layout, sources, data, dim, fixed) for dim in (fixed, capped)]
        maps = contact_group_slot_map([source.ncon], layout.ncon_max, groups)
        exported, = fixed_contact_to_dense_record(data, address, *maps)
        geom = data.contact_geom[0, layout.contact_dim == capped]
        keep = _check_contacts(mjm, source, exported, capped, geom, dtype, table)
        np.testing.assert_array_equal(np.flatnonzero(maps[1][0] >= 0), keep)
        retained.append(keep)
        data = constraint_contact_pyramidal.run(model, data)
        _check_force(mjm, source, model, data, address, slots[0], maps[1][0], keep, constraints)
    assert not np.array_equal(retained[0], retained[1])
