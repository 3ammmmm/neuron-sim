"""Recover sparse C row slopes through uncapped fixed contact slots."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import reference as constraint_contact_elliptic
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from tests.support.contact.fixed_contact_to_dense_record import fixed_contact_to_dense_record
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.contact.slots.mixed_width_slot_map import mixed_width_slot_map
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope
from neuron_sim.contact.slots.uncapped_contact_import import uncapped_contact_import
from tests.contact.slots.test_mixed_width_slot_map_behaviour_3 import _contacts


def _scene(cone, dim, masks, dtype):
    from tests.support.mujoco_reference import mjref

    bodies = ''.join(f'<body pos="{index} 0 0"><joint type="free" frictionloss="{.125 if index == 0 else 0}"/>'
                     f'<geom name="box{index}" type="box" size=".25 .125 .25"/></body>' for index in range(4))
    pairs = ''.join(f'<pair geom1="floor" geom2="box{index}" condim="{dim}" friction="1 .5 .25 .125 .0625"/>'
                    for index in range(4))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option jacobian="sparse" cone="{cone}"/>
        <default><geom contype="0" conaffinity="0"/></default><worldbody>
        <geom name="floor" type="plane" size="5 1 .25"/>{bodies}</worldbody><contact>{pairs}</contact></mujoco>''')
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    sources = []
    for mask in masks:
        source = mujoco.MjData(mjm)
        source.qpos[2::7] = np.where(np.array(list(mask)) == '1', [14, 13, 12, 15], 32).astype(dtype) / 64
        mujoco.mj_forward(mjm, source)
        assert source.ncon == 4 * mask.count('1')
        sources.append(source)
    return mjm, sources, [mjref.contacts(mjm, source) for source in sources]


def _sparse_reference(source, search):
    jacobian = np.zeros((source.nefc, source.model.nv))
    slopes = np.empty(source.nefc)
    for row, (start, count) in enumerate(zip(source.efc_J_rowadr, source.efc_J_rownnz, strict=True)):
        assert 0 < count < source.model.nv
        columns = source.efc_J_colind[start:start + count]
        values = source.efc_J[start:start + count]
        jacobian[row, columns] = values
        slopes[row] = values @ search[columns].astype(np.float64)
    return jacobian, slopes


def _fixed_rows(source, mask, slots, spans, starts, fixed_ids):
    friction = source.efc_type == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
    assert friction.any()
    np.testing.assert_array_equal(fixed_ids[friction], source.efc_id[friction])
    rows = np.full(source.nefc, -1, dtype=np.intp)
    rows[friction] = source.efc_id[friction]
    for index, enabled in enumerate(mask):
        geom = source.model.geom(f'box{index}').id
        records = np.flatnonzero(source.contact.geom[:, 1] == geom)
        if enabled == '0':
            assert not records.size
            np.testing.assert_array_equal(spans[4 * index:4 * index + 4], -1)
            continue
        np.testing.assert_array_equal(slots[records], 4 * index + np.arange(3, -1, -1))
        for record in records:
            owned = np.flatnonzero(~friction & (source.efc_id == record))
            slot = slots[record]
            start, stop = spans[slot]
            assert start == source.contact.efc_address[record] < stop
            np.testing.assert_array_equal(np.arange(start, stop), owned)
            np.testing.assert_array_equal(fixed_ids[owned], slot)
            rows[owned] = starts[slot] + np.arange(stop - start)
    assert np.all(rows >= 0)
    return rows, friction


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
@pytest.mark.parametrize('dim, masks', [(3, ('1011', '1101')), (6, ('1011', '1101')),
                                        (3, ('1111',)), (3, ('0000',))], ids=['holes', 'rolling', 'full', 'empty'])
def test_sparse_slot_slopes(monkeypatch, dtype, cone, dim, masks):
    mjm, sources, records = _scene(cone, dim, masks, dtype)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    assert layout.ncon_max == layout.ncand == 16
    starts = make_constraint_layout(model).contact_efc_address
    loaded = loader.put_data(mjm, sources, model, dtype)
    reverse = np.arange(layout.ncand).reshape(-1, 4)[:, ::-1].ravel()
    candidates = {name: getattr(loaded, 'cand_' + name)[:, reverse] for name in ('dist', 'pos', 'frame')}
    candidates['active'] = candidates['dist'] < 0
    to_slot, to_record = mixed_width_slot_map(layout, dim, candidates, records)
    data, address = uncapped_contact_import(loaded, layout, dim, candidates, records)
    exported = fixed_contact_to_dense_record(data, address, to_record, to_slot)
    valid = data.contact_cand >= 0
    np.testing.assert_array_equal(valid, candidates['active'])
    np.testing.assert_array_equal(address[~valid], -1)
    spans = fixed_slot_force_span(data.contact_dim, address, valid, model.opt.cone)
    assemble = constraint_contact_pyramidal if cone == 'pyramidal' else constraint_contact_elliptic
    data = assemble.run(model, data)
    types = np.stack([source.efc_type for source in sources])
    ids = np.stack([source.efc_id for source in sources])
    fixed = contact_row_id_exchange(types, ids, to_slot)
    restored = contact_row_id_exchange(data.efc_type, data.efc_id, to_record)
    search = np.arange(1, len(masks) * mjm.nv + 1, dtype=dtype).reshape(len(masks), -1) / 8
    slopes = search_row_slope(data.efc_J, data.efc_active, search)
    assert slopes.dtype == dtype
    np.testing.assert_array_equal(slopes[~data.efc_active], 0)

    for env, source in enumerate(sources):
        exported[env]['contact_solreffriction'] = data.contact_solreffriction[env, to_slot[env]]
        _contacts(mjm, source, records[env], exported[env], dtype)
        rows, friction = _fixed_rows(source, masks[env], to_slot[env], spans[env], starts, fixed[env])
        np.testing.assert_array_equal(np.sort(rows), np.flatnonzero(data.efc_active[env]))
        np.testing.assert_array_equal(data.efc_type[env, rows], source.efc_type)
        np.testing.assert_array_equal(data.efc_id[env, rows], fixed[env])
        np.testing.assert_array_equal(restored[env, rows], source.efc_id)
        expected, rates = _sparse_reference(source, search[env])
        for actual in (loaded.efc_J[env, loaded.efc_active[env]], data.efc_J[env, rows]):
            np.testing.assert_array_equal(actual != 0, expected != 0)
            for mask, segment in ((friction, 'constraint_friction_dof'), (~friction, 'constraint_contact_' + cone)):
                testing.assert_fields({'efc_J': actual[mask]}, {'efc_J': expected[mask]}, segment, dtype=dtype)
        np.testing.assert_array_equal(slopes[env, rows], rates)
        if not source.ncon:
            continue

        middle = source.contact.efc_address[source.ncon // 2]
        column = np.flatnonzero(expected[middle])[-1]
        perturbed = search.copy()
        perturbed[env, column] += dtype(2)
        changed = search_row_slope(data.efc_J, data.efc_active, perturbed)
        affected = expected[:, column] != 0
        assert affected.any() and (~affected & ~friction).any()
        _, new_rates = _sparse_reference(source, perturbed[env])
        np.testing.assert_array_equal(changed[env, rows], new_rates)
        np.testing.assert_array_equal(changed[env, rows] != slopes[env, rows], affected)
        np.testing.assert_array_equal(np.delete(changed, env, axis=0), np.delete(slopes, env, axis=0))

        wrong = data.efc_J.copy()
        wrong[env, :, [0, column]] = wrong[env, :, [column, 0]]
        wrong_rates = search_row_slope(wrong, data.efc_active, search)
        with pytest.raises(AssertionError):
            np.testing.assert_array_equal(wrong_rates[env, rows], rates)
        first, second = to_slot[env, :2]
        wrong_rows = rows.copy()
        for slot, other in ((first, second), (second, first)):
            start, stop = spans[env, slot]
            wrong_rows[start:stop] += starts[other] - starts[slot]
        with pytest.raises(AssertionError):
            np.testing.assert_array_equal(slopes[env, wrong_rows], rates)
