"""Independent sparse C row reference for uncapped fixed contact slots."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from tests.support.contact.fixed_contact_to_dense_record import fixed_contact_to_dense_record
from neuron_sim.contact.slots.mixed_width_slot_map import mixed_width_slot_map
from neuron_sim.contact.slots.uncapped_contact_import import uncapped_contact_import
from tests.contact.slots.test_mixed_width_slot_map_behaviour_3 import _contacts


def _check_jacobian(actual, expected, dtype):
    testing.assert_fields({'efc_J': actual}, {'efc_J': expected}, 'constraint_assemble', dtype=dtype)
    np.testing.assert_array_equal(actual != 0, expected != 0)


def sparse_contact_rows(source, record_to_slot, dtype):
    """Map (slot, type, local row) to (C row, stored columns, dense Jacobian row)."""
    mjm = source.model
    assert mujoco.mj_isSparse(mjm)
    dense = np.zeros((source.nefc, mjm.nv), dtype=dtype)
    columns = []
    for row in range(source.nefc):
        start = source.efc_J_rowadr[row]
        stop = start + source.efc_J_rownnz[row]
        assert 0 <= start <= stop <= source.nJ
        indices = source.efc_J_colind[start:stop].copy()
        assert np.all((0 <= indices) & (indices < mjm.nv)) and np.all(np.diff(indices) > 0)
        columns.append(indices)
        dense[row, indices] = source.efc_J[start:stop]

    probes = np.eye(mjm.nv, dtype=dtype)
    products = np.empty((mjm.nv, source.nefc))
    for velocity, result in zip(probes, products, strict=True):
        mujoco.mj_mulJacVec(mjm, source, result, velocity.astype(np.float64))
    _check_jacobian(dense @ probes.T, products.T, dtype)

    slots = contact_row_id_exchange(source.efc_type[None], source.efc_id[None], record_to_slot[None])[0]
    result = {}
    for row in np.flatnonzero(source.efc_type >= int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)):
        record = source.efc_id[row]
        start = source.contact.efc_address[record]
        assert 0 <= start <= row and slots[row] == record_to_slot[record] >= 0
        key = (slots[row], source.efc_type[row], row - start)
        assert key not in result
        result[key] = row, columns[row], dense[row]
    return result


def _scene(dim, slides, dtype):
    bodies = []
    for slot, position in enumerate((0, 1, 2, 4)):
        joint = 'slide' if slot in slides else 'free'
        bodies.append(f'<body pos="{position} 0 0"><joint type="{joint}" frictionloss="{.125 if slot == 0 else 0}"/>'
                      f'<geom name="ball{slot}" size=".25"/></body>')
    pairs = ''.join(f'<pair geom1="floor" geom2="ball{slot}" condim="{dim}"/>' for slot in range(4))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option jacobian="sparse" cone="pyramidal"/>
        <default><geom contype="0" conaffinity="0"/></default><worldbody>
        <geom name="floor" type="plane" size="5 1 .25"/>{''.join(bodies)}</worldbody>
        <contact>{pairs}</contact></mujoco>''')
    for field in (mjm.pair_friction, mjm.pair_solref, mjm.pair_solimp):
        field[:] = field.astype(dtype)
    return mjm


def _check_rows(current, data, env, source, slots, starts, dtype):
    reference = sparse_contact_rows(source, slots, dtype)
    public_slots = {tuple(current.contact_geom[env, slot]): slot
                    for slot in np.flatnonzero(current.contact_cand[env] >= 0)}
    public = []
    fixed = []
    expected = []
    for (slot, kind, offset), (row, columns, values) in reference.items():
        dest = starts[slot] + offset
        assert data.efc_type[env, dest] == kind
        assert data.efc_id[env, dest] == slot
        record = source.efc_id[row]
        assert slots[record] == slot
        geom = source.contact.geom[record]
        public.append(starts[public_slots[tuple(geom)]] + offset)
        body = source.model.geom_bodyid[geom[1]]
        np.testing.assert_array_equal(columns, np.flatnonzero(source.model.dof_bodyid == body))
        fixed.append(dest)
        expected.append(values)
    for state, rows in ((current, public), (data, fixed)):
        active = state.efc_active[env] & (state.efc_type[env] == mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL)
        np.testing.assert_array_equal(np.sort(rows), np.flatnonzero(active))
        if rows:
            _check_jacobian(state.efc_J[env, rows], np.stack(expected), dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('dim', [3, 6])
@pytest.mark.parametrize('slides,frames', [
    ((), (('1011', '1001'), ('0011', '0001'))),
    ((0, 2), (('1101', '1011'), ('0101', '0011'))),
    ((1, 3), (('1111',), ('0000',))),
], ids=['free', 'mixed', 'full-empty'])
def test_sparse_contact_rows(monkeypatch, dtype, dim, slides, frames):
    from tests.support.mujoco_reference import mjref

    mjm = _scene(dim, slides, dtype)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    starts = make_constraint_layout(model).contact_efc_address
    assert layout.ncand == layout.ncon_max == 4
    sources = [mujoco.MjData(mjm) for _ in frames[0]]
    height = mjm.jnt_qposadr + 2 * (mjm.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    data = None
    for masks in frames:
        for source, mask in zip(sources, masks, strict=True):
            source.qpos[height] = np.where(np.array(list(mask)) == '1', [.231, .237, .241, .245], .5).astype(dtype)
            mujoco.mj_forward(mjm, source)
            assert source.ncon == mask.count('1') and source.nf > 0
        records = [mjref.contacts(mjm, source) for source in sources]
        current = loader.put_data(mjm, sources, model, dtype)
        candidates = dict(active=current.cand_dist < 0, pos=current.cand_pos, dist=current.cand_dist,
                          frame=current.cand_frame)
        to_slot, to_record = mixed_width_slot_map(layout, dim, candidates, records)
        data = current if data is None else data.replace(cdof=current.cdof, subtree_com=current.subtree_com)
        data, address = uncapped_contact_import(data, layout, dim, candidates, records)
        exported = fixed_contact_to_dense_record(data, address, to_record, to_slot)
        data = constraint_contact_pyramidal.run(model, data)
        assert data.efc_J.dtype == dtype
        for env, source in enumerate(sources):
            slots = to_slot[env, :source.ncon]
            np.testing.assert_array_equal(layout.pair_geom[slots], source.contact.geom)
            np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(np.array(list(masks[env])) == '1'))
            np.testing.assert_array_equal(to_record[env, slots], np.arange(source.ncon))
            np.testing.assert_array_equal(data.contact_cand[env] >= 0, to_record[env] >= 0)
            exported[env]['contact_solreffriction'] = data.contact_solreffriction[env, slots]
            _contacts(mjm, source, records[env], exported[env], dtype)
            _check_rows(current, data, env, source, slots, starts, dtype)
