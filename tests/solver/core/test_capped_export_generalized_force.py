"""Compare retained fixed-slot Jᵀf with a masked MuJoCo C frame."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from tests.support.contact.contact_row_identity import contact_row_identity
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from tests.support.contact.fixed_contact_to_dense_record import CONTACT, _check_export, fixed_contact_to_dense_record
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.solver.core.solver_final_generalized_force import final_generalized_force
from tests.contact.hfield.test_contact_group_slot_map import _group
from tests.contact.slots.test_mixed_width_slot_map_behaviour_3 import _contacts
from tests.contact.slots.test_contact_row_identity import _setup
from tests.contact.slots.test_mixed_group_forward_records import _frame


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('pose,drop', [
    ((1.5, 1.18, 1.03, 1.08, 1.10), 0),
    ((1.5, 1.10, 1.18, 1.08, 1.03), 1),
    ((1.5, 1.10, 1.03, 1.08, 1.18), 3),
    ((1.5, 1.03, 1.10, 1.08, 1.10), 'tie'),
    ((1.5, 1.10, 1.03, 1.08, 1.50), None),
], ids=['first', 'middle', 'last', 'tie', 'uncut'])
def test_retained_generalized_force(monkeypatch, dtype, pose, drop):
    fixed, capped = 3, 6
    mjm, model, layout, candidate = _setup(monkeypatch, dtype, fixed, capped)
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
    sources, packed, candidates = _frame(mjm, model, [pose], dtype, candidate)
    source, = sources
    data = loader.make_data(model, 1, dtype)
    data.cdof[0] = source.cdof
    data.subtree_com[0] = source.subtree_com
    data, address, slots = contact_row_identity(data, layout, fixed, capped, candidates, packed,
                                                source.efc_type[None], source.efc_id[None])
    groups = [_group(layout, sources, data, dim, fixed) for dim in (fixed, capped)]
    maps = contact_group_slot_map([source.ncon], layout.ncon_max, groups)
    exported, = fixed_contact_to_dense_record(data, address, *maps)
    data = constraint_contact_pyramidal.run(model, data)
    starts = make_constraint_layout(model).contact_efc_address
    spans = fixed_slot_force_span(data.contact_dim, address, data.contact_cand >= 0, model.opt.cone)[0]
    contact = source.efc_type >= CONTACT
    rows = np.flatnonzero(contact & (slots[0] >= 0))
    targets = slots[0, rows]
    dest = starts[targets] + (rows - address[0, targets])
    data.efc_force[0, dest] = source.efc_force[rows]

    ordered = slots[0, exported['efc_address']]
    assert np.all(ordered >= 0)
    dense = np.concatenate([starts[slot] + np.arange(spans[slot, 1] - spans[slot, 0]) for slot in ordered])
    np.testing.assert_array_equal(np.sort(dense), np.flatnonzero(data.efc_active[0]))
    jacobian = data.efc_J[0, dense]
    force = data.efc_force[0, dense]

    if drop is None:
        keep = np.arange(source.ncon)
        assert source.ncon == 3
        exported['contact_solreffriction'] = data.contact_solreffriction[0, ordered]
        _contacts(mjm, source, mjref.contacts(mjm, source), exported, dtype)
    else:
        geom = data.contact_geom[0, layout.contact_dim == capped]
        keep = _check_export(mjm, source, exported, capped, geom, dtype, metrics.Tolerances.load())
        if drop != 'tie':
            np.testing.assert_array_equal(keep, np.delete(np.arange(source.ncon), drop))

    selected = contact & np.isin(source.efc_id, keep)
    np.testing.assert_array_equal(rows, np.flatnonzero(selected))
    expected_jacobian = source.efc_J.reshape(source.nefc, mjm.nv)[selected]
    testing.assert_fields({'efc_J': jacobian}, {'efc_J': expected_jacobian},
                          'constraint_contact_pyramidal', dtype=dtype)
    np.testing.assert_array_equal(force, source.efc_force[selected].astype(dtype))
    expected = np.empty(mjm.nv)
    mujoco.mj_mulJacTVec(mjm, source, expected, np.where(selected, source.efc_force, 0))
    dofs = np.flatnonzero(expected)
    assert len(dofs) == len(keep)

    def compare(payload, matrix):
        active = np.ones((1, len(payload)), dtype=bool)
        actual = final_generalized_force(payload[None], active, matrix[None])
        testing.assert_fields({'qfrc_constraint': actual}, {'qfrc_constraint': expected[None]},
                              'solve_cg@training', dtype=dtype)

    compare(force, jacobian)
    with pytest.raises(AssertionError, match='qfrc_constraint'):
        compare(np.roll(force, spans[ordered[0], 1] - spans[ordered[0], 0]), jacobian)
    wrong = jacobian.copy()
    extremes = dofs[np.argsort(expected[dofs])[[0, -1]]]
    wrong[:, extremes] = jacobian[:, extremes[::-1]]
    with pytest.raises(AssertionError, match='qfrc_constraint'):
        compare(force, wrong)
    if drop is not None:
        deleted = contact & ~selected
        extra = source.efc_J.reshape(source.nefc, mjm.nv)[deleted].astype(dtype)
        with pytest.raises(AssertionError, match='qfrc_constraint'):
            compare(np.r_[force, source.efc_force[deleted].astype(dtype)], np.vstack((jacobian, extra)))
