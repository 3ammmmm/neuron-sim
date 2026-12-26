"""Inserting a normal row shifts packed elliptic rows, not their fixed-slot owner."""

import copy

import mujoco
import numpy as np
import pytest

from tests.support.contact.contact_import_env import contact_import_env
from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.contact_rows.elliptic_slot_finish.reference import elliptic_slot_finish
from neuron_sim.constraint.contact_rows.elliptic_slot_rows import elliptic_slot_rows
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.constraint.contact_rows.frictionless_slot_finish.reference import frictionless_slot_finish
from neuron_sim.constraint.contact_rows.frictionless_slot_row import frictionless_slot_row


def _scene(dim, override):
    return mujoco.MjModel.from_xml_string(f"""<mujoco>
      <option cone="elliptic" jacobian="dense" impratio="3"/>
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody>
        <geom name="floor" type="plane" size="4 2 1"/>
        <body pos="-1 0 .25"><joint type="slide" axis="0 0 1"/><geom name="slider" size=".25" mass="2"/></body>
        <body pos="1 0 .237" quat="2 1 -2 1"><freejoint/><geom name="rotor" size=".25" mass="1"/></body>
      </worldbody>
      <contact>
        <pair geom1="floor" geom2="slider" condim="1" margin=".003"
              solref=".021 .7" solimp=".43 .72 .08 .5 2"/>
        <pair geom1="floor" geom2="rotor" condim="{dim}" margin=".007" friction="1 .6 .24 .15 .08"
              solref=".053 .95" solreffriction="{override}" solimp=".78 .96 .05 .5 2"/>
      </contact></mujoco>""")


def _assemble(mjm, model, source, data, address, owners, spans):
    layout = make_constraint_layout(model)
    data.efc_type[:] = layout.efc_type
    live = data.contact_cand >= 0
    rotating = live & (data.contact_dim > 1)
    jac = np.zeros((2, 2, 1, live.size, model.nv, 3), data.dtype)
    for slot in np.flatnonzero(rotating[0]):
        point = data.contact_pos[0, slot].astype(np.float64)
        for side, geom in enumerate(data.contact_geom[0, slot]):
            linear, angular = np.empty((2, 3, model.nv))
            mujoco.mj_jac(mjm, source, linear, angular, point, mjm.geom_bodyid[geom])
            jac[side, :, 0, slot] = linear.T, angular.T
    packed = np.full((1, source.nefc, model.nv), np.nan, data.dtype)
    for slot in np.flatnonzero(live[0] & ~rotating[0]):
        normal, pos, margin = frictionless_slot_row(model, data, slot)
        packed[:, address[0, slot]] = normal
        row = layout.contact_efc_address[slot]
        data.efc_pos[:, row], data.efc_margin[:, row] = pos, margin
    packed = elliptic_slot_rows(packed, data.contact_frame, data.contact_dim, address, rotating, *jac[0], *jac[1])
    for slot in np.flatnonzero(live[0]):
        start, stop = spans[0, slot]
        rows = layout.contact_efc_address[slot] + np.arange(stop - start)
        data.efc_active[0, rows] = True
        data.efc_id[0, rows] = owners[0, start:stop]
        data.efc_J[0, rows] = packed[0, start:stop]
        bodies = model.geom_bodyid[data.contact_geom[0, slot]]
        weight = model.body_invweight0[bodies, 0].sum()
        data.efc_invweight[0, rows[0]] = weight
        if rotating[0, slot]:
            data.efc_pos[0, rows[0]] = data.contact_dist[0, slot]
            data.efc_margin[0, rows[0]] = data.contact_includemargin[0, slot]
            friction = data.contact_friction[0, slot, :len(rows) - 1]
            data.efc_invweight[0, rows[1:]] = weight / model.opt.impratio * (friction[0] / friction)**2
        data.efc_pos_imp[0, rows] = data.efc_pos[0, rows[0]] - data.efc_margin[0, rows[0]]
    return elliptic_slot_finish(model, frictionless_slot_finish(model, data))


def _frame(mjm, model, dtype, inserted, moving, metrics, mjref):
    source = mujoco.MjData(mjm)
    source.qpos[0] = dtype(-.014 if inserted else .25)
    if moving:
        source.qvel[:] = np.asarray([-.29, .14, -.38, .21, .57, -.83, 1.13], dtype=dtype)
    mujoco.mj_forward(mjm, source)
    assert source.ncon == 1 + inserted
    records = mjref.contacts(mjm, source)
    data = loader.make_data(model, 1, dtype).replace(**{
        key: getattr(source, key)[None].astype(dtype) for key in ('cdof', 'subtree_com', 'qvel')})
    data, address, owners = contact_import_env(model, data, copy.copy(source))
    replay = None
    if dtype == np.float32:
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, records)]
    match = metrics.match_contacts(mjm, [records], loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), data.dtype.name, data.dtype, params=True,
                                   pointwise=True, replay=replay)
    for check in match.results:
        assert check.ok, check.line()
    assert match.count == source.ncon
    live = data.contact_cand >= 0
    np.testing.assert_array_equal(live, [[inserted, True]])
    np.testing.assert_array_equal(address, [[0 if inserted else -1, int(inserted)]])
    spans = fixed_slot_force_span(data.contact_dim, address, live, model.opt.cone)
    np.testing.assert_array_equal(spans[~live], -1)
    result = _assemble(mjm, model, source, data, address, owners, spans)
    expected_active = np.ones(1 + mjm.pair_dim[1], dtype=bool)
    expected_active[0] = inserted
    np.testing.assert_array_equal(result.efc_active[0], expected_active)
    jac = source.efc_J.reshape(source.nefc, model.nv)
    for record, contact in enumerate(source.contact):
        slot, = np.flatnonzero(mjm.pair_geom2 == contact.geom[1])
        assert data.contact_dim[0, slot] == contact.dim == mjm.pair_dim[slot]
        np.testing.assert_array_equal(data.contact_geom[0, slot], contact.geom)
        packed = np.flatnonzero(source.efc_id == record)
        np.testing.assert_array_equal(packed, contact.efc_address + np.arange(contact.dim))
        np.testing.assert_array_equal(spans[0, slot], [packed[0], packed[-1] + 1])
        np.testing.assert_array_equal(owners[0, packed], slot)
        rows = slot + np.arange(contact.dim)
        np.testing.assert_array_equal(result.efc_id[0, rows], slot)
        np.testing.assert_array_equal(result.efc_type[0, rows], source.efc_type[packed])
        fields = ('efc_pos', 'efc_margin', 'efc_D', 'efc_aref')
        got = {key: getattr(result, key)[0, rows] for key in fields}
        want = {key: getattr(source, key)[packed] for key in fields}
        testing.assert_fields({'efc_J': result.efc_J[0, rows]}, {'efc_J': jac[packed]},
                              'constraint_assemble', dtype=dtype)
        testing.assert_fields(got, want, 'constraint_assemble', dtype=dtype)
        solref = np.tile(contact.solref, (contact.dim, 1))
        if np.any(contact.solreffriction):
            solref[1:] = contact.solreffriction
        segment = 'constraint_contact_frictionless' if contact.dim == 1 else 'constraint_contact_elliptic'
        testing.assert_fields({'efc_solref': result.efc_solref[0, rows], 'efc_solimp': result.efc_solimp[0, rows]},
                              {'efc_solref': solref, 'efc_solimp': np.tile(contact.solimp, (contact.dim, 1))},
                              segment, dtype=dtype)
        if contact.dim > 1:
            assert np.linalg.matrix_rank(jac[packed[3:], -3:]) == contact.dim - 3
            if moving:
                assert np.all(source.efc_aref[packed[3:]] != 0)
    geometry = np.r_[data.contact_dist[0, 1], data.contact_pos[0, 1], data.contact_frame[0, 1].ravel()]
    return spans[0, 1], geometry


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('dim', [4, 6])
@pytest.mark.parametrize('override,moving', [('0 0', True), ('.091 1.2', True), ('.091 1.2', False)],
                         ids=['fallback', 'override', 'stationary'])
def test_insert_normal_before_rotor(dtype, dim, override, moving, monkeypatch):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = _scene(dim, override)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    before, after = [_frame(mjm, model, dtype, inserted, moving, metrics, mjref) for inserted in (False, True)]
    np.testing.assert_array_equal(after[0], before[0] + 1)
    np.testing.assert_array_equal(after[1], before[1])
