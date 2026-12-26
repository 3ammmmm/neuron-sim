"""Check height-field constraint identities against current C prism sources."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.contact.slots.scatter_contact_row_address import scatter_contact_row_address
from tests.support.contact.hfield_convex_exchange import hfield_convex_exchange
from tests.runtime.test_hfield_convex_entry_fixture import check_entry, entry_inputs
from tests.contact.hfield.test_hfield_convex_exchange import _write
from tests.contact.hfield.test_hfield_box_interval import _state
from tests.support.cases.hfield_convex_c_cases import PENETRATING


def _reference(model, state, sources, capacity):
    slots = np.full(state.ncon, -1, np.int32)
    for kind, hits in sources.items():
        pair = [model.geom('ground').id, model.geom(kind).id]
        records = np.flatnonzero(np.all(state.contact.geom == pair, axis=1))
        assert len(records) == len(hits)
        slots[records] = hits
    assert np.all(slots >= 0)
    spans = np.full((capacity, 2), -1, np.int32)
    owners = np.full(state.nefc, -1, np.int32)
    for record, contact in enumerate(state.contact):
        start = contact.efc_address
        assert 0 <= start < state.nefc
        kind = state.efc_type[start]
        if kind == mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL:
            width = 2 * (contact.dim - 1)
        else:
            assert kind == mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC
            width = contact.dim
        stop = start + width
        assert stop <= state.nefc and np.all(owners[start:stop] == -1)
        np.testing.assert_array_equal(state.efc_type[start:stop], kind)
        owners[start:stop] = record
        spans[slots[record]] = start, stop
    assert np.all(owners >= 0)
    np.testing.assert_array_equal(owners, state.efc_id)
    return slots[owners], spans


def _batch(states, field):
    values = [getattr(state, field) for state in states]
    result = np.full((len(states), max(map(len, values))), -1, np.int32)
    for row, value in zip(result, values, strict=True):
        row[:len(value)] = value
    return result


def _check(model, layout, states, expected, maps):
    to_slot, to_record = maps
    types = _batch(states, 'efc_type')
    ids = _batch(states, 'efc_id')
    fixed = contact_row_id_exchange(types, ids, to_slot)
    for env, (row_slots, _) in enumerate(expected):
        np.testing.assert_array_equal(fixed[env, :len(row_slots)], row_slots, err_msg='wrong row source')
    restored = contact_row_id_exchange(types, fixed, to_record)
    np.testing.assert_array_equal(restored, _batch(states, 'efc_id'), strict=True)
    np.testing.assert_array_equal(types, _batch(states, 'efc_type'), strict=True)
    addresses = _batch([state.contact for state in states], 'efc_address')
    starts = scatter_contact_row_address(addresses, to_record)
    dims = np.broadcast_to(layout.contact_dim, starts.shape)
    spans = fixed_slot_force_span(dims, starts, to_record >= 0, model.opt.cone)
    reference = np.stack([span for _, span in expected])
    np.testing.assert_array_equal(starts, reference[..., 0], strict=True)
    np.testing.assert_array_equal(spans, reference, strict=True)
    return fixed, spans


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('moving', ['box', 'mesh'])
@pytest.mark.parametrize('cone', [mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtCone.mjCONE_ELLIPTIC])
@pytest.mark.parametrize('nenv', [1, 2])
def test_cross_cell_constraint_roundtrip(monkeypatch, dtype, moving, cone, nenv):
    from tests.support.mujoco_reference import mjref

    model, layout, tables, seed, poses = entry_inputs(dtype, moving, stationary_face=True)
    model.opt.cone = cone
    buffers = {name: np.repeat(value, nenv, axis=0) for name, value in seed.items()}
    guard = model.geom('guard').id
    (_, guard_start, _), = layout.candidates[model.geom('ground').id, guard, 3]
    body = model.geom(moving).bodyid[0]
    horizontal = model.jnt_qposadr[model.body_jntadr[body]]
    history = []
    for shift in (0., .51):
        qpos = np.array(PENETRATING * 2)
        qpos[horizontal] += shift
        states = [_state(model, qpos, dtype)]
        if nenv == 2:
            states.append(_state(model, poses[0].qpos, dtype))
        buffers = _write(layout, tables, buffers, states, dtype)
        packed, expected = [], []
        for env, state in enumerate(states):
            mujoco.mj_comPos(model, state)
            mujoco.mj_collision(model, state)
            mujoco.mj_makeConstraint(model, state)
            packed.append(mjref.contacts(model, state))
            candidates = {name: value[env:env + 1] for name, value in buffers.items()}
            sources = check_entry(model, state.qpos, dtype, candidates)
            expected.append(_reference(model, state, sources, layout.ncon_max))

        dist = buffers['cand_dist'].copy()
        dist[:, guard_start:] = CONTACT_INACTIVE_DIST
        maps = hfield_convex_exchange(layout, 3, dict(buffers, cand_dist=dist), packed)
        fixed, spans = _check(model, layout, states, expected, maps)
        records = np.flatnonzero(states[0].contact.geom[:, 1] == model.geom(moving).id)
        assert len(records) > 1
        history.append((maps, fixed, spans, maps[0][0, records]))

    (previous, old_ids, old_spans, before), (_, new_ids, new_spans, after) = history
    assert len(before) == len(after) and np.any(before // 2 != after // 2)
    if nenv == 2:
        assert states[0].nefc != states[1].nefc > 0
        np.testing.assert_array_equal(old_ids[1], new_ids[1])
        np.testing.assert_array_equal(old_spans[1], new_spans[1])
    with pytest.raises(AssertionError, match='wrong row source'):
        _check(model, layout, states, expected, previous)
    collapsed = maps[0].copy()
    collapsed[0, records] = after[0]
    with pytest.raises(AssertionError, match='wrong row source'):
        _check(model, layout, states, expected, (collapsed, maps[1]))
