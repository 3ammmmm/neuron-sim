"""Export fixed-slot pyramidal Jacobians in the current frame's C row order."""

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
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.contact.slots.mixed_width_slot_map import mixed_width_slot_map
from neuron_sim.contact.slots.uncapped_contact_import import uncapped_contact_import


def _scene(dim, dtype):
    bodies = ''.join(f'<body pos="{index} 0 .25"><joint type="free" frictionloss="{.125 if index == 0 else 0}"/>'
                     f'<geom name="ball{index}" size=".25"/></body>' for index in range(4))
    pairs = ''.join(f'<pair geom1="floor" geom2="ball{index}" condim="{dim}"/>' for index in range(4))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option jacobian="dense" cone="pyramidal"/>
        <default><geom contype="0" conaffinity="0"/></default><worldbody>
        <geom name="floor" type="plane" size="5 1 .25"/>{bodies}</worldbody><contact>{pairs}</contact></mujoco>''')
    for field in (mjm.pair_friction, mjm.pair_solref, mjm.pair_solimp):
        field[:] = field.astype(dtype)
    return mjm


def _forward(mjm, mask, dtype):
    source = mujoco.MjData(mjm)
    source.qpos[2::7] = np.where(np.array(list(mask)) == '1', [.231, .237, .241, .245], .5).astype(dtype)
    mujoco.mj_forward(mjm, source)
    assert source.ncon == mask.count('1')
    return source


def _contacts(mjm, source, records, exported, dtype):
    from tests.support.mujoco_reference import metrics

    for name in ('geom', 'dim'):
        np.testing.assert_array_equal(exported['contact_' + name], records[name])
    np.testing.assert_array_equal(exported['efc_address'], source.contact.efc_address)
    replay = None
    if dtype == np.float32:
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, records)]
    level = np.dtype(dtype).name
    got = {name: value[None] for name, value in exported.items() if name.startswith('contact_')}
    match = metrics.match_contacts(mjm, [records], got, 'contact_assemble', metrics.Tolerances.load(), level, level,
                                   params=True, pointwise=dtype == np.float64, replay=replay)
    assert all(item.ok for item in match.results), [item.line() for item in match.results if not item.ok]
    assert match.count == source.ncon


def _check_rows(data, env, source, slots, spans, starts, packed_ids, dtype):
    kind = mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL
    active = np.flatnonzero(source.efc_type == kind)
    assert source.nefc > len(active)
    expected = source.efc_J[:source.nefc * source.model.nv].reshape(source.nefc, -1)[active]
    fixed = []
    for record, slot in enumerate(slots):
        rows = np.flatnonzero((source.efc_type == kind) & (source.efc_id == record))
        start, stop = spans[slot]
        assert 0 <= start < stop <= source.nefc
        np.testing.assert_array_equal(np.arange(start, stop), rows)
        fixed.extend(starts[slot] + np.arange(stop - start))
    fixed = np.asarray(fixed, dtype=np.intp)
    np.testing.assert_array_equal(np.sort(fixed), np.flatnonzero(data.efc_active[env] & (data.efc_type[env] == kind)))
    np.testing.assert_array_equal(data.efc_type[env, fixed], source.efc_type[active])
    np.testing.assert_array_equal(data.efc_id[env, fixed], slots[source.efc_id[active]])
    np.testing.assert_array_equal(packed_ids[env, fixed], source.efc_id[active])

    def compare(jacobian):
        testing.assert_fields({'efc_J': jacobian[fixed]}, {'efc_J': expected},
                              'constraint_contact_pyramidal', dtype=dtype)

    compare(data.efc_J[env])
    if len(slots) >= 2:
        wrong = data.efc_J[env].copy()
        first, second = (np.flatnonzero(expected[source.efc_id[active] == record].any(axis=0))
                         for record in (0, 1))
        assert len(first) == len(second) > 0 and not np.intersect1d(first, second).size
        wrong[:, first], wrong[:, second] = wrong[:, second], wrong[:, first]
        with pytest.raises(AssertionError, match='efc_J'):
            compare(wrong)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('dim', [3, 6])
@pytest.mark.parametrize('frames', [(('1011', '0101'), ('0011', '0001')), (('1111',), ('0000',))],
                         ids=['different-holes', 'full-to-empty'])
def test_fixed_slot_jacobian(monkeypatch, dtype, dim, frames):
    from tests.support.mujoco_reference import mjref

    mjm = _scene(dim, dtype)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    starts = make_constraint_layout(model).contact_efc_address
    assert layout.ncon_max == layout.ncand == 4
    data = None
    for masks in frames:
        sources = [_forward(mjm, mask, dtype) for mask in masks]
        records = [mjref.contacts(mjm, source) for source in sources]
        current = loader.put_data(mjm, sources, model, dtype)
        data = current if data is None else data.replace(cdof=current.cdof, subtree_com=current.subtree_com)
        candidates = dict(active=current.cand_dist < 0, pos=current.cand_pos, dist=current.cand_dist,
                          frame=current.cand_frame)
        to_slot, to_record = mixed_width_slot_map(layout, dim, candidates, records)
        data, address = uncapped_contact_import(data, layout, dim, candidates, records)
        exported = fixed_contact_to_dense_record(data, address, to_record, to_slot)
        data = constraint_contact_pyramidal.run(model, data)
        valid = data.contact_cand >= 0
        np.testing.assert_array_equal(address[~valid], -1)
        spans = fixed_slot_force_span(data.contact_dim, address, valid, model.opt.cone)
        np.testing.assert_array_equal(spans[~valid], -1)
        packed_ids = contact_row_id_exchange(data.efc_type, data.efc_id, to_record)
        for env, source in enumerate(sources):
            slots = to_slot[env, :source.ncon]
            np.testing.assert_array_equal(to_slot[env, source.ncon:], -1)
            np.testing.assert_array_equal(np.flatnonzero(valid[env]), np.flatnonzero(np.array(list(masks[env])) == '1'))
            np.testing.assert_array_equal(layout.pair_geom[slots], source.contact.geom)
            exported[env]['contact_solreffriction'] = data.contact_solreffriction[env, slots]
            _contacts(mjm, source, records[env], exported[env], dtype)
            _check_rows(data, env, source, slots, spans[env], starts, packed_ids, dtype)
