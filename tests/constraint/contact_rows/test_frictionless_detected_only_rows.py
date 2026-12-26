"""A gap contact keeps its geometry but cannot claim a neighbor's normal row."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.constraint.contact_rows.frictionless_slot_finish.reference import frictionless_slot_finish
from neuron_sim.constraint.contact_rows.frictionless_slot_row import frictionless_slot_row

XML = '''<mujoco><option jacobian="dense" timestep=".001953125"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody><geom name="base" size="1"/>
    <body pos="0 .125 0"><joint type="slide" axis="1 0 0"/><geom name="left" size=".25" mass="1"/></body>
    <body pos=".25 0 0"><joint type="slide" axis="0 1 0"/><geom name="right" size=".25" mass="2"/></body>
  </worldbody><contact>
    <pair geom1="base" geom2="left" condim="1" margin=".015" gap=".1"
          solref=".023 .71" solimp=".51 .85 .12 .45 2"/>
    <pair geom1="base" geom2="right" condim="1" margin=".031" gap=".125"
          solref=".047 1.13" solimp=".72 .96 .16 .55 3"/>
  </contact></mujoco>'''
ROW_FIELDS = ('efc_J', 'efc_pos', 'efc_margin')


def _assemble(model, data, active):
    layout = make_constraint_layout(model)
    env, slot = np.nonzero(active)
    row = layout.contact_efc_address[slot]
    data.efc_active.fill(False)
    data.efc_active[env, row] = True
    data.efc_type[:] = layout.efc_type
    data.efc_id[:] = layout.efc_id
    inputs = ('cdof', 'subtree_com', 'contact_geom', 'contact_pos', 'contact_frame',
              'contact_dist', 'contact_includemargin')
    live = loader.make_data(model, len(env), data.dtype).replace(**{
        name: getattr(data, name)[env] for name in inputs})
    values = frictionless_slot_row(model, live, slot)
    for name, value in zip(ROW_FIELDS, values, strict=True):
        assert value.dtype == data.dtype
        getattr(data, name)[env, row] = value
    data.efc_pos_imp[env, row] = values[1] - values[2]
    bodies = model.geom_bodyid[data.contact_geom[env, slot]]
    data.efc_invweight[env, row] = model.body_invweight0[bodies, 0].sum(axis=1)
    return frictionless_slot_finish(model, data)


def _check_rows(mjm, source, data, env):
    pairs = list(zip(mjm.pair_geom1, mjm.pair_geom2, strict=True))
    slots = np.array([pairs.index(tuple(pair)) for pair in source.contact.geom], dtype=int)
    np.testing.assert_array_equal(np.flatnonzero(data.contact_cand[env] >= 0), slots)
    assert data.ncon[env] == source.ncon
    fields = ('geom', 'dim', 'dist', 'pos', 'frame', 'includemargin', 'solref', 'solimp')
    got = {'contact_' + name: getattr(data, 'contact_' + name)[env, slots] for name in fields}
    want = {'contact_' + name: getattr(source.contact, name) for name in fields}
    want['contact_frame'] = want['contact_frame'].reshape(-1, 3, 3)
    testing.assert_fields(got, want, 'narrowphase_sphere_sphere', dtype=data.dtype)

    rows = np.flatnonzero(data.efc_active[env])
    assert len(rows) == source.nefc
    owners = data.efc_id[env, rows]
    address = np.full(len(pairs), -1, dtype=int)
    address[owners] = np.arange(len(rows))
    np.testing.assert_array_equal(address[slots], source.contact.efc_address)
    jac = source.efc_J.reshape(-1, mjm.nv)
    np.testing.assert_array_equal(jac != 0, np.eye(mjm.nv, dtype=bool)[slots[source.efc_id]])
    np.testing.assert_array_equal(data.efc_J[env, rows] != 0, jac != 0)
    want = dict(efc_id=slots[source.efc_id], efc_type=source.efc_type, efc_J=jac,
                efc_pos=source.efc_pos, efc_margin=source.efc_margin)
    got = {name: getattr(data, name)[env, rows] for name in want}
    testing.assert_fields(got, want, 'constraint_contact_frictionless', dtype=data.dtype)
    want = dict(efc_D=source.efc_D, efc_aref=source.efc_aref)
    got = {name: getattr(data, name)[env, rows] for name in want}
    testing.assert_fields(got, want, 'constraint_assemble', dtype=data.dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('qvel', [(0, 0), (.173, -.289)], ids=['rest', 'moving'])
@pytest.mark.parametrize('nenv', [1, 4])
def test_detected_only_rows(monkeypatch, dtype, qvel, nenv):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = mujoco.MjModel.from_xml_string(XML)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    params = make_contact_params(model)
    table = metrics.Tolerances.load()
    sources = [mujoco.MjData(mjm) for _ in range(nenv)]
    data = loader.make_data(model, nenv, dtype)
    for first, addresses in [(1.31, [-1, 0]), (1.207, [0, 1]), (1.32, [-1, 0]), (1.6, [0]), (1.31, [-1, 0])]:
        poses = [(first, 1.189), (1.207, 1.3), (1.31, 1.3), (1.6, 1.6)][:nenv]
        for source, pose in zip(sources, poses, strict=True):
            source.qpos[:] = np.asarray(pose, dtype=dtype)
            source.qvel[:] = np.asarray(qvel, dtype=dtype)
            mujoco.mj_forward(mjm, source)
        np.testing.assert_array_equal(sources[0].contact.efc_address, addresses)
        if nenv > 1:
            np.testing.assert_array_equal(sources[1].contact.efc_address, [0, -1])
            assert sources[2].ncon == 2 and sources[2].nefc == sources[3].ncon == 0
        inputs = ('geom_xpos', 'geom_xmat', 'cdof', 'subtree_com', 'qvel')
        data = data.replace(**{
            name: np.asarray([getattr(source, name) for source in sources], dtype).reshape(getattr(data, name).shape)
            for name in inputs})
        active = contact_assemble.run(model, data)
        detected = active.cand_dist < params.includemargin + params.gap
        data = _contact_compact.compact(model, active, validity=[(slice(None), detected)])
        records = [mjref.contacts(mjm, source) for source in sources]
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, record)
                  for source, record in zip(sources, records, strict=True)] if dtype == np.float32 else None
        match = metrics.match_contacts(mjm, records, loader.get_data(model, data), 'contact_assemble',
                                       table, data.dtype.name, dtype, params=True, replay=replay)
        for result in match.results:
            assert result.ok, result.line()
        assert match.count == sum(source.nefc for source in sources)
        data = _assemble(model, data, active.contact_cand >= 0)
        for env, source in enumerate(sources):
            _check_rows(mjm, source, data, env)
