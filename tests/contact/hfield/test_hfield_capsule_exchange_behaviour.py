"""Follow this frame's compact C contacts to the rows that claim fixed prism slots."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.hfield.hfield_sphere_slot_ranges import hfield_sphere_slot_ranges
from neuron_sim.contact.core.mesh import make_convex
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from neuron_sim.contact.hfield.hfield_capsule_pair import hfield_capsule_pair
from neuron_sim.contact.hfield.hfield_sphere_pair.reference import hfield_sphere_pair
from tests.support.contact.hfield_capsule_exchange import hfield_capsule_exchange
from tests.contact.hfield.test_hfield_candidate_scatter_behaviour_2 import MODEL, _ball_source, _intervals
from tests.contact.hfield.test_hfield_capsule_retained_origin import _by_prism


def _check_rows(state, fixed, ranges, cap, ball, cap_sources, ball_source):
    seen = []
    origins = {}
    for record, contact in enumerate(state.contact):
        ground, solid = contact.geom
        assert ground == 0 and solid in ranges
        start = contact.efc_address
        assert start >= 0 and contact.dim == 3
        rows = np.arange(start, start + 2 * (contact.dim - 1))
        seen.extend(rows)
        np.testing.assert_array_equal(state.efc_type[rows], mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL)
        np.testing.assert_array_equal(state.efc_id[rows], record)
        slots = fixed[0, rows]
        assert all(slot in ranges[solid] for slot in slots), f'wrong pair interval for record {record}: {slots}'
        np.testing.assert_array_equal(slots, slots[0])
        source = ranges[solid].index(slots[0])
        if solid == ball:
            assert source == ball_source
        else:
            assert solid == cap and source in cap_sources
            fields = dict(contact_geom=contact.geom, contact_pos=contact.pos, contact_dist=contact.dist,
                          contact_frame=contact.frame.reshape(3, 3))
            testing.assert_fields(fields, cap_sources[source], 'narrowphase_hfield_capsule', dtype=np.float64)
            origins[record] = source
    np.testing.assert_array_equal(sorted(seen), np.arange(state.nefc))
    assert set(origins.values()) == cap_sources.keys() and len(origins) == len(cap_sources)
    return origins


def _frame(mjm, state, model, terrain, ranges, nslot, dtype):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    cap, ball = mjm.geom('cap').id, mjm.geom('ball').id
    ref = mjref.contacts(mjm, state)
    ground_pos, cap_pos, ball_pos = state.geom_xpos.astype(dtype)[:, None]
    ground_mat, cap_mat, _ = state.geom_xmat.astype(dtype).reshape(3, 1, 3, 3)
    args = terrain, ground_pos, ground_mat, cap_pos, cap_mat, model.geom_size[cap], (0, cap)
    to_slot, _ = hfield_capsule_exchange(*args, _intervals(ranges[cap]), nslot, [ref])
    capsule = hfield_capsule_pair(*args)
    sphere = hfield_sphere_pair(terrain, ground_pos, ground_mat, ball_pos, model.geom_size[ball, 0])
    sphere_record, = np.flatnonzero((ref['geom'] == [0, ball]).all(axis=1))
    sphere_hit, = np.flatnonzero(sphere.valid[0])
    assert to_slot[0, sphere_record] == -1
    to_slot[0, sphere_record] = ranges[ball][sphere.prism_id[sphere_hit]]

    got = dict(contact_geom=np.empty((1, nslot, 2), int), contact_includemargin=np.zeros((1, nslot), dtype))
    for solid, contacts in ((ball, sphere), (cap, capsule)):
        span = ranges[solid]
        got['contact_geom'][:, span] = [0, solid]
        for field in ('dist', 'pos', 'frame'):
            values = getattr(contacts, field)
            key = 'contact_' + field
            if key not in got:
                got[key] = np.empty((1, nslot, *values.shape[2:]), dtype)
            got[key][:, span] = np.where(contacts.valid, values, CONTACT_INACTIVE_DIST) if field == 'dist' else values
    match = metrics.match_contacts(mjm, [ref], got, 'contact_assemble', metrics.Tolerances.load(),
                                   np.dtype(dtype).name, dtype, pointwise=True)
    assert all(check.ok for check in match.results), [check.line() for check in match.results if not check.ok]

    fixed = contact_row_id_exchange(state.efc_type[None], state.efc_id[None], to_slot)
    cap_sources = _by_prism(terrain, mjm.geom_size[cap, 0], state.geom_xpos[cap])
    assert 1 < len(cap_sources) < mujoco.mjMAXCONPAIR
    ball_source = _ball_source(terrain, state.geom_xpos[ball], mjm.geom_size[ball, 0])
    args = ranges, cap, ball, cap_sources, ball_source
    origins = _check_rows(state, fixed, *args)
    for record, contact in enumerate(state.contact):
        assert match.slot_to_mj[0][fixed[0, contact.efc_address]] == record
    bad = fixed.copy()
    bad[0, state.contact[next(iter(origins))].efc_address] = fixed[0, state.contact[sphere_record].efc_address]
    with pytest.raises(AssertionError, match='wrong pair interval'):
        _check_rows(state, bad, *args)
    return origins


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('cross', [False, True], ids=['before', 'after'])
def test_packed_row_sources(monkeypatch, dtype, cross):
    from tests.support.mujoco_reference import mjref

    mjm = mujoco.MjModel.from_xml_string(MODEL)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    terrains = make_convex(model).hfields
    asset = model.geom_dataid[0]
    spans, nslot = hfield_sphere_slot_ranges(terrains, [asset, asset])
    ranges = dict(zip((mjm.geom('ball').id, mjm.geom('cap').id), spans, strict=True))
    state = mujoco.MjData(mjm)
    state.qpos[7:10] = np.array([-.34, -.62, .041], dtype)
    history = []
    for cap_x in ((.18, .68) if cross else (.18,)):
        state.qpos[:3] = np.array([cap_x, .21, .19], dtype)
        mujoco.mj_forward(mjm, state)
        history.append(_frame(mjm, state, model, terrains[asset], ranges, nslot, dtype))
    if cross:
        before, after = history
        assert set(after.values()) - set(before.values())
        assert any(before[record] != after[record] for record in before.keys() & after.keys())
