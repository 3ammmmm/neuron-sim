# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: retained sparse rows.
"""Compare current fixed-slot Jacobian products with untruncated C row velocities."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.contact.contact_row_identity import contact_row_identity
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from tests.support.contact.fixed_contact_to_dense_record import fixed_contact_to_dense_record
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from tests.contact.hfield.test_contact_group_slot_map import _group
from tests.contact.slots.test_fixed_slot_force_span import _compact
from tests.contact.slots.test_capped_contact_import_behaviour import _retained
from tests.constraint.core.test_capped_sparse_export import CAPPED, FIRST, FIXED, LAST, MIDDLE, _reference, _scene
from tests.contact.slots.test_mixed_group_forward_records import _frame


def _contacts(mjm, source, records, exported, geom, dtype):
    from tests.support.mujoco_reference import metrics

    keep = _retained(records, CAPPED, geom, dtype)
    expected = {name: values[keep] for name, values in records.items()}
    np.testing.assert_array_equal(exported['contact_geom'], source.contact.geom[keep])
    np.testing.assert_array_equal(exported['efc_address'], source.contact.efc_address[keep])
    replay = None
    if dtype == np.float32:
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, records)]
    got = {name: values[None] for name, values in exported.items()}
    match = metrics.match_contacts(mjm, [expected], got, 'contact_assemble', metrics.Tolerances.load(),
                                   np.dtype(dtype).name, dtype, pointwise=True, replay=replay)
    assert match.count == len(keep)
    assert all(item.ok for item in match.results), [item.line() for item in match.results if not item.ok]
    return keep


def _velocity(values, columns, offsets, qvel, expected):
    products = values * qvel[columns]
    velocity = np.add.reduceat(products, offsets[:-1])
    testing.assert_fields({'efc_vel': velocity}, {'efc_vel': expected}, 'constraint_assemble', '*', qvel.dtype)
    return velocity


def _rows(mjm, source, data, env, layout, keep, slots, spans, owners, probe):
    expected_rows, offsets, columns, values = _reference(source, keep)
    rows, intervals = _compact(source.efc_type, slots, spans)
    np.testing.assert_array_equal(rows, expected_rows)
    np.testing.assert_array_equal(np.flatnonzero(owners >= 0), rows)
    fixed = list(range(layout.nf))
    structure = np.zeros((len(rows), mjm.nv), dtype=bool)
    structure[np.arange(layout.nf), layout.efc_id[:layout.nf]] = True
    for record, slot, (start, stop) in zip(keep, slots, intervals, strict=True):
        np.testing.assert_array_equal(source.efc_id[rows[start:stop]], record)
        np.testing.assert_array_equal(owners[rows[start:stop]], slot)
        fixed.extend(layout.contact_efc_address[slot] + np.arange(stop - start))
        body = mjm.geom_bodyid[data.contact_geom[env, slot, 1]]
        structure[start:stop] = mjm.dof_bodyid == body
    np.testing.assert_array_equal(np.flatnonzero(data.efc_active[env]), np.sort(fixed))
    np.testing.assert_array_equal(layout.efc_type[fixed], source.efc_type[rows])
    np.testing.assert_array_equal(layout.efc_id[fixed], owners[rows])
    jacobian = data.efc_J[env, fixed]
    assert not jacobian[~structure].any()
    actual_columns = np.nonzero(structure)[1]
    actual_offsets = np.r_[0, structure.sum(axis=1).cumsum()]
    np.testing.assert_array_equal(actual_offsets, offsets)
    np.testing.assert_array_equal(actual_columns, columns)
    payload = jacobian[structure]
    testing.assert_fields({'efc_J': payload, 'efc_aref': data.efc_aref[env, fixed]},
                          {'efc_J': values, 'efc_aref': source.efc_aref[rows]}, 'constraint_assemble', dtype=data.dtype)
    expected = source.efc_vel[rows]
    velocity = _velocity(payload, actual_columns, actual_offsets, data.qvel[env], expected)
    if probe is not None:
        dropped, replacement = probe
        assert not np.isin(dropped, columns).any() and np.isin(replacement, columns).all()
        wrong = actual_columns.copy()
        for current, stale in zip(replacement, dropped, strict=True):
            wrong[actual_columns == current] = stale
        with pytest.raises(AssertionError, match='^efc_vel: '):
            _velocity(payload, wrong, actual_offsets, data.qvel[env], expected)
    return velocity, set(columns)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', [mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtCone.mjCONE_ELLIPTIC])
@pytest.mark.parametrize('case', ['swap', 'shrink', 'tie', 'dropped'])
def test_current_sparse_velocity(monkeypatch, dtype, cone, case):
    mjm = _scene(dtype)
    mjm.opt.cone = cone
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    constraints = make_constraint_layout(model)
    candidate = {key: entries[0][1] for key, entries in layout.candidates.items()}
    capped = np.flatnonzero(layout.contact_dim == CAPPED)
    assert len(capped) == constraints.nf == 2
    frames = [LAST, FIRST]
    if case == 'shrink':
        frames[1] = (1.5, 1.5, 1.03)
    elif case == 'tie':
        frames[1] = (1.10, 1.10, 1.03)
    elif case == 'dropped':
        frames.append(FIRST)
    nenv = 2 if case == 'swap' else 1
    data = loader.make_data(model, nenv, dtype)
    qvel = np.arange(1, nenv * mjm.nv + 1, dtype=dtype).reshape(nenv, -1) / 7
    dropped, replacement = [np.flatnonzero(mjm.dof_bodyid == mjm.geom(name).bodyid[0])
                            for name in ('ball1', 'ball4')]
    if case == 'dropped':
        qvel[0, dropped] = qvel[0, replacement]
    history = []
    for index, moving in enumerate(frames):
        poses = [(1.5, first, 0, second, 1.08, third, 0) for first, second, third in (moving, MIDDLE)[:nenv]]
        sources, packed, points = _frame(mjm, model, poses, dtype, candidate)
        probe = None
        if index == 2:
            qvel = qvel.copy()
            qvel[0, dropped] += (100, -200)
            np.testing.assert_array_equal(np.flatnonzero(qvel[0] != data.qvel[0]), dropped)
            probe = dropped, replacement
        for env, source in enumerate(sources):
            source.qvel[:] = qvel[env]
            mujoco.mj_forward(mjm, source)
            data.cdof[env] = source.cdof
            data.subtree_com[env] = source.subtree_com
        data = data.replace(qvel=qvel)
        types = np.stack([source.efc_type for source in sources])
        ids = np.stack([source.efc_id for source in sources])
        data, address, owners = contact_row_identity(data, layout, FIXED, CAPPED, points, packed, types, ids)
        groups = [_group(layout, sources, data, dim, FIXED) for dim in (FIXED, CAPPED)]
        forward, reverse = contact_group_slot_map([source.ncon for source in sources], layout.ncon_max, groups)
        exports = fixed_contact_to_dense_record(data, address, forward, reverse)
        spans = fixed_slot_force_span(data.contact_dim, address, data.contact_cand >= 0, model.opt.cone)
        data = constraint_assemble.run(model, data)
        batch = []
        for env, source in enumerate(sources):
            keep = _contacts(mjm, source, packed[env], exports[env], data.contact_geom[env, capped], dtype)
            slots = reverse[env, keep]
            np.testing.assert_array_equal(np.flatnonzero(reverse[env] >= 0), keep)
            np.testing.assert_array_equal(forward[env, slots], keep)
            np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(data.contact_cand[env] >= 0))
            velocity, columns = _rows(mjm, source, data, env, constraints, keep, slots, spans[env], owners[env], probe)
            batch.append((set(source.contact.geom[keep, 1]), columns, velocity))
        if nenv > 1:
            assert batch[0][0] != batch[1][0] and batch[0][1] != batch[1][1]
        history.append(batch[0])
    before, after = history[:2]
    assert after[0] - before[0] and after[1] - before[1]
    assert len(before[0]) == 3 and len(after[0]) == (2 if case == 'shrink' else 3)
    if case == 'dropped':
        assert history[2][:2] == after[:2]
        np.testing.assert_array_equal(history[2][2], after[2])
