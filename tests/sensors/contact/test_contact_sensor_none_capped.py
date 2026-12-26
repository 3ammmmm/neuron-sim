# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: test retained REDUCE_NONE records.
"""Compare separate geometry and force sensors against the same compact C frame."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.contact.contact_row_identity import contact_row_identity
from tests.support.sensors import contact_sensor_unreduced_geometry, contact_unreduced_force_writeback
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from tests.support.contact.fixed_contact_to_dense_record import fixed_contact_to_dense_record
from tests.contact.hfield.test_contact_group_slot_map import _group
from tests.sensors.contact.test_contact_netforce_writeback_behaviour import CONTACT, _contacts, _retained
from tests.contact.slots.test_mixed_group_forward_records import _frame


def _put_rows(source, data, env, identities, starts):
    slots = {tuple(data.contact_geom[env, slot]): slot for slot in np.flatnonzero(data.contact_cand[env] >= 0)}
    keep = _retained(source, slots, data.dtype)
    rows = np.flatnonzero(source.efc_type >= CONTACT)
    records = source.efc_id[rows]
    expected = [slots.get(tuple(source.contact.geom[record]), -1) for record in records]
    np.testing.assert_array_equal(identities[rows], expected)
    source.efc_force[:] = ((1 + 20 * env + np.arange(source.nefc)) ** 2 / 7).astype(data.dtype)
    source.contact.friction[:] = source.contact.friction.astype(data.dtype)
    active = rows[identities[rows] >= 0]
    offset = active - source.contact.efc_address[source.efc_id[active]]
    dest = starts[identities[active]] + offset
    data.efc_force[env, dest] = source.efc_force[active]
    data.efc_active[env, dest] = True
    for record in np.flatnonzero(keep):
        slot = slots[tuple(source.contact.geom[record])]
        assert data.efc_active[env, starts[slot]] == (source.contact.efc_address[record] >= 0)
    return keep


def _model(dtype, cone, capacity):
    from tests.support.mujoco_reference import mjref

    bodies, pairs = [], []
    for index, axis in enumerate(('1 0 0', '0 1 0', '-1 0 0', '0 -1 0', '0 0 1', '0 0 -1')):
        base = 'target' if index < 4 else 'other'
        group = 'condim="3" gap=".125"' if index < 5 else 'condim="1"'
        bodies.append(f'<body><joint type="slide" axis="{axis}"/><geom name="ball{index}" size=".25"/></body>')
        pairs.append(f'<pair geom1="{base}" geom2="ball{index}" {group} friction=".73 .51 .1 .1 .1"/>')
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="{cone}"/>
      <default><geom contype="0" conaffinity="0"/></default>
      <custom><numeric name="max_contact_points" data="2"/></custom>
      <worldbody><geom name="target" size="1"/><geom name="other" size="1"/>{''.join(bodies)}</worldbody>
      <contact>{''.join(pairs)}</contact><sensor><clock/>
        <contact geom1="target" reduce="none" num="{capacity}" data="dist pos normal"/>
        <contact geom1="target" reduce="none" num="{capacity}" data="force"/>
      <clock/></sensor></mujoco>''')
    return mjref.round_model_f32(mjm) if dtype == np.float32 else mjm


def _read(mjm, source, records, dtype, *, stale_rows=False):
    ref = copy.copy(source)
    ref.ncon = len(records)
    for field in ('geom', 'dim', 'dist', 'pos', 'frame', 'friction', 'efc_address'):
        values = getattr(source.contact, field)[records]
        if values.dtype.kind == 'f':
            values = values.astype(dtype)
        if field != 'efc_address' or not stale_rows:
            getattr(ref.contact, field)[:] = values
    ref.sensordata.fill(-83)
    mujoco.mj_sensorPos(mjm, ref)
    mujoco.mj_sensorAcc(mjm, ref)
    return ref.sensordata.copy()


def _compare(mjm, actual, expected, sensor, stage, dtype):
    start = mjm.sensor_adr[sensor]
    interval = slice(start, start + mjm.sensor_dim[sensor])
    testing.assert_fields({'sensordata': actual[interval]}, {'sensordata': expected[interval]}, stage, dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('capacity', [1, 2, 3], ids=['short', 'exact', 'wide'])
def test_none_capped(monkeypatch, dtype, cone, capacity):
    mjm = _model(dtype, cone, capacity)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    candidate = {key: entries[0][1] for key, entries in layout.candidates.items()}
    starts = make_constraint_layout(model).contact_efc_address
    frames = [((1.11, 1.09, 1.06, 1.03, 1.10, 1.08), (1.11, 1.06, 1.06, 1.03, 1.10, 1.08)),
              ((1.35, 1.29, 1.33, 1.32, 1.04, 1.08), (1.35, 1.31, 1.33, 1.29, 1.04, 1.08)),
              ((1.5,) * 6,) * 2]
    nenv = 1 if capacity == 1 else 2
    data = loader.make_data(model, nenv, dtype)
    data.sensordata.fill(101)
    for step, poses in enumerate(frames):
        sources, packed, points = _frame(mjm, model, poses[:nenv], dtype, candidate)
        types = np.stack([source.efc_type for source in sources])
        ids = np.stack([source.efc_id for source in sources])
        data, address, identities = contact_row_identity(data, layout, 1, 3, points, packed, types, ids)
        data.efc_active.fill(False)
        data.efc_force.fill(-97)
        retained = [_put_rows(source, data, env, identities[env], starts) for env, source in enumerate(sources)]
        _contacts(mjm, sources, retained, data)
        groups = [_group(layout, sources, data, dim, 1) for dim in (1, 3)]
        maps = contact_group_slot_map([source.ncon for source in sources], layout.ncon_max, groups)
        exported = fixed_contact_to_dense_record(data, address, *maps)
        data = contact_sensor_unreduced_geometry.run(model, data)
        data = contact_unreduced_force_writeback.run(model, data)
        assert data.sensordata.dtype == dtype
        np.testing.assert_array_equal(data.sensordata[:, [0, -1]], 101)
        for env, source in enumerate(sources):
            records = np.flatnonzero(retained[env])
            np.testing.assert_array_equal(exported[env]['contact_geom'], source.contact.geom[records])
            np.testing.assert_array_equal(exported[env]['efc_address'], source.contact.efc_address[records])
            expected = _read(mjm, source, records, dtype)
            actual = data.sensordata[env]
            _compare(mjm, actual, expected, 1, 'sensor_pos', dtype)
            _compare(mjm, actual, expected, 2, 'sensor_acc', dtype)
            if step == 2:
                assert source.ncon == 0
                np.testing.assert_array_equal(actual[1:-1], 0)
                continue
            matches = np.flatnonzero(source.contact.geom[:, 0] == mjm.geom('target').id)
            kept = matches[retained[env][matches]]
            assert len(matches) == 4 and matches[0] not in kept
            assert len(kept) == 2 - step
            if step == 1:
                assert source.contact.efc_address[kept[0]] == -1
                assert np.any(actual[1:8])
                np.testing.assert_array_equal(actual[8:-1], 0)
            else:
                assert source.contact.dist[kept[0]] > source.contact.dist[kept[1]]
                assert np.all(source.contact.efc_address[kept] >= 0)
                capped = np.flatnonzero(source.contact.dim == 3)
                premature = np.setdiff1d(capped, matches[capacity:])
                ranked = premature[np.argsort(source.contact.dist[premature], kind='stable')]
                early = _read(mjm, source, np.sort(ranked[:2]), dtype)
                stale = _read(mjm, source, records, dtype, stale_rows=True)
                with pytest.raises(AssertionError):
                    _compare(mjm, early, expected, 1, 'sensor_pos', dtype)
                with pytest.raises(AssertionError):
                    _compare(mjm, stale, expected, 2, 'sensor_acc', dtype)
