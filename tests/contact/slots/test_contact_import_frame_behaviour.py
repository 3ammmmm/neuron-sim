"""A detected sphere pair can own geometry without owning solver rows."""

import mujoco
import numpy as np
import pytest

from tests.support.contact.contact_import_env import contact_import_env
from neuron_sim.runtime import loader
from neuron_sim.contact.slots.single_candidate_slot_map import single_candidate_slot_map
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.contact.slots.contact_import_frame import contact_import_frame
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from tests.support.contact.contact_import_env import _compare, _prepare


def _model(cone, moving):
    bodies = ''.join(f'<body><joint type="slide" axis="{axis}"/><geom name="ball{index}" size=".25"/></body>'
                     for index, axis in enumerate(('1 0 0', '0 1 0', '0 0 1')))
    pairs = ''.join(f'<pair geom1="base" geom2="ball{index}" condim="3" margin=".0625" '
                    f'gap="{.125 if index == moving else 0}"/>' for index in range(3))
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="{cone}"/>
      <default><geom contype="0" conaffinity="0"/></default><worldbody>
      <geom name="base" size="1"/>{bodies}</worldbody><contact>{pairs}</contact></mujoco>''')


def _check_force(mjm, source, model, data, address, slots, moving, neighbor):
    from tests.support.mujoco_reference import metrics

    spans = fixed_slot_force_span(data.contact_dim, address, data.contact_cand >= 0, model.opt.cone)
    starts = make_constraint_layout(model).contact_efc_address
    data.efc_active.fill(False)
    data.efc_force.fill(np.nan)
    for record, slot in enumerate(slots):
        rows = np.flatnonzero(source.efc_id == record)
        start, stop = spans[0, slot]
        if not rows.size:
            assert (start, stop) == (-1, -1)
            continue
        np.testing.assert_array_equal(np.arange(start, stop), rows)
        target = starts[slot] + np.arange(stop - start)
        data.efc_active[0, target] = True
        data.efc_force[0, target] = source.efc_force[start:stop]

    force = contact_force(model, data)[0]
    assert force.dtype == data.dtype and force[neighbor, 0] > 0
    np.testing.assert_array_equal(force[address[0] < 0], 0)
    ids = np.arange(source.ncon)
    result = metrics.check_contact_force(mjm, source, force[slots], data.dtype.name, ids=ids)
    assert result.ok, result.line()
    if address[0, moving] < 0:
        start, stop = spans[0, neighbor]
        target = starts[moving] + np.arange(stop - start)
        data.efc_active[0, target] = True
        data.efc_force[0, target] = source.efc_force[start:stop]
        wrong = contact_force(model, data)[0]
        assert wrong[moving, 0] > 0
        assert not metrics.check_contact_force(mjm, source, wrong[slots], data.dtype.name, ids=ids).ok
    else:
        assert force[moving, 0] > 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
@pytest.mark.parametrize('hole,moving', [(0, 1), (2, 1), (0, 2), (2, 0)])
def test_gap_row_ownership(monkeypatch, dtype, cone, hole, moving):
    mjm, source, model, data = _prepare(monkeypatch, _model(cone, moving), dtype)
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    active = loader.make_data(model, 1, dtype)
    layout = make_contact_layout(model)
    params = make_contact_params(model)
    assert layout.ncand == layout.ncon_max == 3
    np.testing.assert_array_equal(layout.contact_dim, [3, 3, 3])
    np.testing.assert_array_equal(params.geom, np.column_stack((mjm.pair_geom1, mjm.pair_geom2)))
    np.testing.assert_array_equal(params.gap, mjm.pair_gap)
    np.testing.assert_array_equal(params.includemargin, mjm.pair_margin)
    neighbor = 3 - hole - moving
    by_geom = {mjm.geom(f'ball{slot}').id: slot for slot in range(3)}
    table = metrics.Tolerances.load()
    for distance, live in [(.125, False), (-.047, True), (.09375, False)]:
        pose = np.full(3, 2., dtype=dtype)
        pose[moving], pose[neighbor] = 1.25 + distance, 1.14
        source.qpos[:] = pose.astype(np.float64)
        mujoco.mj_forward(mjm, source)
        records = mjref.contacts(mjm, source)
        assert source.ncon == 2 and source.nefc > 0
        assert np.all(source.efc_type >= int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS))
        slots = np.array([by_geom[geom] for geom in records['geom'][:, 1]])
        np.testing.assert_array_equal(np.sort(slots), np.delete(np.arange(3), hole))
        np.testing.assert_array_equal(records['active'], (slots == neighbor) | live)
        np.testing.assert_array_equal(records['efc_address'] >= 0, records['active'])
        assert np.all(records['dist'] < (params.margin + params.gap)[slots])

        to_slot, to_record = single_candidate_slot_map(layout, 3, records['geom'][None], [source.ncon])
        np.testing.assert_array_equal(to_slot[0], slots)
        candidates = np.where(to_record >= 0, np.arange(3, dtype=np.int32), -1)
        data, address = contact_import_frame(data.replace(contact_cand=candidates), [records], to_record,
                                             to_slot, layout.contact_dim)
        assert data.ncon[0] == 2 and data.contact_dist[0, hole] == CONTACT_INACTIVE_DIST
        np.testing.assert_array_equal(data.contact_cand, candidates)
        _compare(source, data, address, slots, np.arange(2), 'narrowphase_sphere_sphere')
        expected = np.full((1, 3), -1, np.int32)
        expected[0, slots] = records['efc_address']
        np.testing.assert_array_equal(address, expected)
        ids = contact_row_id_exchange(source.efc_type[None], source.efc_id[None], to_slot)
        np.testing.assert_array_equal(ids, slots[source.efc_id][None])

        active, active_address, active_ids = contact_import_env(model, active, source)
        np.testing.assert_array_equal(active_address, expected)
        np.testing.assert_array_equal(active_ids, ids)
        np.testing.assert_array_equal(active.contact_cand, np.where(expected >= 0, candidates, -1))
        kept = np.flatnonzero(records['active'])
        _compare(source, active, active_address, slots[kept], kept, 'narrowphase_sphere_sphere')
        replay = None
        if dtype == np.float32:
            replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, records)]
        match = metrics.match_contacts(mjm, [records], loader.get_data(model, data), 'contact_assemble',
                                       table, data.dtype.name, dtype, params=True, replay=replay)
        for result in match.results:
            assert result.ok, result.line()
        assert match.count == 1 + live
        _check_force(mjm, source, model, data, address, slots, moving, neighbor)
