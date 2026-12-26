import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime.loader import make_data, put_model
from tests.support.fixtures import assert_fields
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from neuron_sim.types import ConeType
from tests.contact.hfield.test_contact_group_slot_map import _group
from tests.contact.slots.test_mixed_group_forward_records import _frame
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from tests.support.contact.contact_row_identity import contact_row_identity
from tests.support.contact.fixed_contact_to_dense_record import CONTACT, fixed_contact_to_dense_record

CAPPED = 3


def test_slot_without_rows():
    dim = np.array([[3, 1, 6]], dtype=np.int32)
    address = np.array([[-1, 17, 17]], dtype=np.int32)
    valid = np.array([[True, True, False]])
    spans = fixed_slot_force_span(dim, address, valid, ConeType.PYRAMIDAL)
    np.testing.assert_array_equal(spans, [[[-1, -1], [17, 18], [-1, -1]]])


@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('small,large', [(1, 4), (3, 6)])
def test_span_and_decoded_force(cone, dtype, small, large):
    dims = (large, small, small)
    bodies = ''.join(f'<body pos="{index} 0 .125"><joint/><geom name="s{index}"/></body>'
                     for index in range(len(dims)))
    pairs = ''.join(f'<pair geom1="floor" geom2="s{index}" condim="{dim}" friction="1 .5 .25 .125 .0625"/>'
                    for index, dim in enumerate(dims))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="{cone}"/>
        <default><joint type="slide" axis="0 0 1" frictionloss="1"/>
        <geom size=".25" contype="0" conaffinity="0"/></default>
        <worldbody><geom name="floor" type="plane" size="4 4 .125"/>{bodies}</worldbody>
        <contact>{pairs}</contact></mujoco>''')
    model = put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    assert layout.ncand == layout.ncon_max == len(dims)
    geom_to_slot = {mjm.geom(f's{index}').id: slot for slot, index in enumerate(np.argsort(dims, kind='stable'))}
    raised = [(2,), (1,), (), (0, 1, 2)]
    data = make_data(model, len(raised), dtype)
    static_start = make_constraint_layout(model).contact_efc_address
    address = np.zeros_like(data.contact_dim)
    dim = np.zeros_like(address)
    expected_span = np.full((*address.shape, 2), -1, dtype=address.dtype)
    expected_force = np.zeros((*address.shape, 6))
    sources = []
    for env, lifted in enumerate(raised):
        source = mujoco.MjData(mjm)
        source.qpos[list(lifted)] = dtype(.58)
        mujoco.mj_forward(mjm, source)
        assert source.ncon == len(dims) - len(lifted)
        source.efc_force[:] = ((1 + np.arange(source.nefc)) ** 2 + 100 * env).astype(dtype)
        sources.append(source)
        for index, contact in enumerate(source.contact):
            slot = geom_to_slot[contact.geom2]
            rows = np.flatnonzero((source.efc_type >= int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)) &
                                  (source.efc_id == index))
            np.testing.assert_array_equal(rows, np.arange(rows[0], rows[-1] + 1))
            expected_span[env, slot] = rows[0], rows[-1] + 1
            address[env, slot] = contact.efc_address
            dim[env, slot] = contact.dim
            data.contact_cand[env, slot] = layout.candidates[(*contact.geom, contact.dim)][0][1]
            data.contact_friction[env, slot] = contact.friction
            mujoco.mj_contactForce(mjm, source, index, expected_force[env, slot])

    valid = data.contact_cand >= 0
    np.testing.assert_array_equal(valid[:2], [[True, False, True], [False, True, True]])
    spans = fixed_slot_force_span(dim, address, valid, model.opt.cone)
    assert_fields({'span': spans}, {'span': expected_span}, 'contact_force')
    data.efc_force.fill(np.nan)
    for env, source in enumerate(sources):
        for slot, (start, stop) in enumerate(spans[env]):
            if start < 0:
                continue
            dest = slice(static_start[slot], static_start[slot] + stop - start)
            data.efc_force[env, dest] = source.efc_force[start:stop]
            data.efc_active[env, dest] = True
    actual = contact_force(model, data)
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual, expected_force)


def _scene(monkeypatch, dtype, cone, fixed):
    from tests.support.mujoco_reference import mjref

    dims = (fixed, CAPPED, CAPPED, fixed, CAPPED, fixed, CAPPED)
    bodies = ''.join(f'<body><joint type="slide" frictionloss="{int(index in (0, 2))}"/>'
                     f'<geom name="ball{index}" size=".25"/></body>' for index in range(len(dims)))
    pairs = ''.join(f'<pair geom1="base" geom2="ball{index}" condim="{dim}"/>'
                    for index, dim in enumerate(dims))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="{cone}" jacobian="dense"/>
        <default><geom contype="0" conaffinity="0"/></default>
        <custom><numeric name="max_contact_points" data="3"/></custom>
        <worldbody><geom name="base" size="1"/>{bodies}</worldbody><contact>{pairs}</contact></mujoco>''')
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    candidate = {key: entries[0][1] for key, entries in layout.candidates.items()}
    return mjm, model, layout, candidate


def _reference(source, fixed):
    contact = source.efc_type >= CONTACT
    prefix = np.flatnonzero(~contact)
    np.testing.assert_array_equal(prefix, [0, 1])
    np.testing.assert_array_equal(source.efc_id[prefix], [0, 2])
    ranked = sorted((index for index, item in enumerate(source.contact) if item.dim == CAPPED),
                    key=lambda index: source.contact[index].dist)
    assert len(set(source.contact.dist[ranked])) == len(ranked)
    keep = [index for index, item in enumerate(source.contact) if item.dim == fixed or index in ranked[:3]]
    rows = np.flatnonzero(~contact | np.isin(source.efc_id, keep))
    owners = source.efc_id[rows].copy()
    spans = np.empty((len(keep), 2), dtype=np.int32)
    for dense, record in enumerate(keep):
        positions = np.flatnonzero(contact[rows] & (source.efc_id[rows] == record))
        spans[dense] = positions[0], positions[-1] + 1
        owners[positions] = dense
    return keep, rows, spans, owners


def _compact(types, slots, spans):
    prefix = np.flatnonzero(types < CONTACT)
    rows = list(prefix)
    intervals = np.empty((len(slots), 2), dtype=np.int32)
    for dense, slot in enumerate(slots):
        start, stop = spans[slot]
        assert 0 <= start < stop <= len(types)
        intervals[dense] = len(rows), len(rows) + stop - start
        rows.extend(range(start, stop))
    return np.asarray(rows), intervals


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
@pytest.mark.parametrize('fixed', [1, 4], ids=['fixed-first', 'capped-first'])
@pytest.mark.parametrize('nenv', [1, 4])
def test_compact_rows(monkeypatch, dtype, cone, fixed, nenv):
    """Slot spans compact the C rows of retained contacts in slot order; dropped contacts keep no rows."""
    mjm, model, layout, candidate = _scene(monkeypatch, dtype, cone, fixed)
    heights = [(12, 7, 2, 5, 3, 6, 1), (5, 2, 6, 12, 1, 4, 3),
               (5, 1, 12, 4, 2, 6, 3), (12,) * 7]
    sources, packed, points = _frame(mjm, model, 1 + np.array(heights[:nenv]) / 32, dtype, candidate)
    width = max(source.nefc for source in sources)
    types = np.full((nenv, width), -1, dtype=np.int32)
    ids = np.full_like(types, -1)
    for env, source in enumerate(sources):
        types[env, :source.nefc] = source.efc_type
        ids[env, :source.nefc] = source.efc_id
    data, address, identities = contact_row_identity(make_data(model, nenv, dtype), layout, fixed, CAPPED,
                                                     points, packed, types, ids)
    groups = [_group(layout, sources, data, dim, fixed) for dim in (fixed, CAPPED)]
    forward, reverse = contact_group_slot_map([src.ncon for src in sources], layout.ncon_max, groups)
    exported = fixed_contact_to_dense_record(data, address, forward, reverse)
    valid = data.contact_cand >= 0
    spans = fixed_slot_force_span(data.contact_dim, address, valid, model.opt.cone)
    np.testing.assert_array_equal(valid, forward >= 0)
    np.testing.assert_array_equal(spans[~valid], -1)
    slot_to_dense = np.full_like(forward, -1)
    for env, mapping in enumerate(reverse):
        slots = mapping[mapping >= 0]
        slot_to_dense[env, slots] = np.arange(len(slots))
    dense_ids = contact_row_id_exchange(types, identities, slot_to_dense)
    old_ids = contact_row_id_exchange(types, identities, forward)

    for env, source in enumerate(sources):
        keep, expected_rows, expected_spans, owners = _reference(source, fixed)
        holes = np.flatnonzero(~valid[env, layout.contact_dim == fixed])
        np.testing.assert_array_equal(holes, ([0], [1], [], [0, 1, 2])[env])
        assert source.ncon - len(keep) == int(env < 2)
        assert data.ncon[env] == len(keep)
        np.testing.assert_array_equal(np.flatnonzero(reverse[env] >= 0), keep)
        slots = reverse[env, keep]
        np.testing.assert_array_equal(forward[env, slots], keep)
        np.testing.assert_array_equal(np.flatnonzero(valid[env]), np.sort(slots))
        for record, slot in zip(keep, slots, strict=True):
            owned = np.flatnonzero((source.efc_type >= CONTACT) & (source.efc_id == record))
            np.testing.assert_array_equal(spans[env, slot], [owned[0], owned[-1] + 1])
            np.testing.assert_array_equal(identities[env, owned], slot)
        np.testing.assert_array_equal(exported[env]['efc_address'], source.contact.efc_address[keep])
        rows, intervals = _compact(types[env, :source.nefc], slots, spans[env])
        np.testing.assert_array_equal(rows, expected_rows)
        np.testing.assert_array_equal(intervals, expected_spans)
        np.testing.assert_array_equal(types[env, rows], source.efc_type[expected_rows])
        np.testing.assert_array_equal(dense_ids[env, rows], owners)
        dropped = (source.efc_type >= CONTACT) & ~np.isin(source.efc_id, keep)
        rejected = np.flatnonzero(dropped)
        np.testing.assert_array_equal(identities[env, rejected], -1)
        np.testing.assert_array_equal(dense_ids[env, rejected], -1)
        np.testing.assert_array_equal(old_ids[env, rows], source.efc_id[expected_rows])
        if rejected.size:
            with pytest.raises(AssertionError):
                np.testing.assert_array_equal(old_ids[env, rows], owners)
