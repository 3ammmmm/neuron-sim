"""Track both ends of one capsule against C's packed contacts and solver rows."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.slots.uncapped_contact_slots import slot_of_candidate
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import reference as constraint_contact_elliptic
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.core.contact_force import contact_force
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.constraint.contact_rows.frictionless_slot_row import frictionless_slot_row
from neuron_sim.contact.slots.scatter_contact_row_address import scatter_contact_row_address

XML = '''<mujoco><option cone="{cone}" jacobian="dense"/>
  <default><geom condim="{dim}"/></default>
  <worldbody>
    <geom type="box" size=".3 .3 .05" pos="3 0 0"/>
    <geom name="box" type="box" size=".3 .3 .05"/>
    <body><freejoint/>
      <geom name="cap" type="capsule" size=".05 .1" margin=".01" gap=".04"/>
    </body>
  </worldbody></mujoco>'''
FRAMES = ((.098, .07, 2), (.11, .07, 1), (.11, -.07, 1), (.125, -.07, 0),
          (.2, .07, 0), (.11, .07, 1), (.098, 0, 2))
FIELDS = ('efc_J', 'efc_pos', 'efc_margin')


def _forward(mjm, source, dtype, pair, frame):
    height, tilt, count = frame
    half = (np.pi / 2 + tilt) / 2
    quat = (np.cos(half), 0, np.sin(half), 0) if tilt else (.5, .5, .5, .5)
    source.qpos[:] = np.array([0, 0, height, *quat], dtype)
    mujoco.mj_fwdPosition(mjm, source)
    for field in (source.geom_xpos, source.geom_xmat, source.cdof, source.subtree_com):
        field[:] = field.astype(dtype)
    mujoco.mj_collision(mjm, source)
    mujoco.mj_makeConstraint(mjm, source)
    mujoco.mj_island(mjm, source)
    mujoco.mj_projectConstraint(mjm, source)
    mujoco.mj_forwardSkip(mjm, source, mujoco.mjtStage.mjSTAGE_POS, 1)
    contact = source.contact
    assert source.ncon == (0 if height == .2 else 2)
    assert np.all(contact.geom == pair)
    live = contact.efc_address >= 0
    assert live.sum() == count
    np.testing.assert_array_equal(live, contact.dist < contact.includemargin)
    if source.ncon:
        assert (contact.dist[0] == contact.dist[1]) == (tilt == 0)
        assert np.prod(contact.pos[:, 0]) < 0
        assert np.all(contact.dist < contact.includemargin + mjm.geom_gap[pair[0]])
    if count == 1:
        assert contact.pos[live, 0].item() * tilt > 0


def _match(mjm, model, data, sources, detection=False):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    records = [mjref.contacts(mjm, source) for source in sources]
    got = loader.get_data(model, data)
    if detection:
        gap = mjm.geom_gap[mjm.geom('cap').id]
        for record in records:
            record['includemargin'] += gap
            record['active'] = record['dist'] < record['includemargin']
        got['contact_includemargin'] = got['contact_includemargin'] + data.dtype.type(gap)
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, record)
                  for source, record in zip(sources, records, strict=True)]
    match = metrics.match_contacts(mjm, records, got, 'contact_assemble', metrics.Tolerances.load(),
                                   data.dtype.name, data.dtype, params=True, pointwise=True, replay=replay)
    for result in match.results:
        assert result.ok, result.line()
    return match.slot_to_mj


def _assemble(model, data, dim):
    if dim > 1:
        if model.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL:
            return constraint_contact_pyramidal.run(model, data)
        return constraint_contact_elliptic.run(model, data)
    starts = make_constraint_layout(model).contact_efc_address
    live = (data.contact_cand >= 0) & (data.contact_dist < data.contact_includemargin)
    data.efc_active[:, starts] = live
    for slot in np.flatnonzero(live.any(axis=0)):
        values = frictionless_slot_row(model, data, np.full(data.nenv, slot))
        for name, value in zip(FIELDS, values, strict=True):
            getattr(data, name)[live[:, slot], starts[slot]] = value[live[:, slot]]
    return data


def _check_rows(mjm, model, data, sources, to_record, to_slot):
    from tests.support.mujoco_reference import metrics

    layout = make_constraint_layout(model)
    packed = np.full_like(to_slot, -1)
    for env, source in enumerate(sources):
        packed[env, :source.ncon] = source.contact.efc_address
    address = scatter_contact_row_address(packed, to_record)
    spans = fixed_slot_force_span(data.contact_dim, address, data.contact_cand >= 0, model.opt.cone)
    data.efc_force.fill(np.nan)
    for env, source in enumerate(sources):
        slots = to_slot[env, :source.ncon]
        np.testing.assert_array_equal(address[env, slots], source.contact.efc_address)
        np.testing.assert_array_equal(address[env, to_record[env] < 0], -1)
        np.testing.assert_array_equal(spans[env, address[env] < 0], -1)
        types, ids = source.efc_type[None], source.efc_id[None]
        owners = contact_row_id_exchange(types, ids, to_slot[env:env + 1])
        restored = contact_row_id_exchange(types, owners, to_record[env:env + 1])
        np.testing.assert_array_equal(restored, ids)
        fixed = np.full(source.nefc, -1, dtype=int)
        for record, slot in enumerate(slots):
            rows = np.flatnonzero(source.efc_id == record)
            start, stop = spans[env, slot]
            if not rows.size:
                assert (start, stop) == (-1, -1)
                continue
            np.testing.assert_array_equal(np.arange(start, stop), rows)
            np.testing.assert_array_equal(owners[0, rows], slot)
            fixed[rows] = layout.contact_efc_address[slot] + np.arange(rows.size)
        np.testing.assert_array_equal(np.flatnonzero(data.efc_active[env]), np.sort(fixed))
        np.testing.assert_array_equal(layout.efc_id[fixed], owners[0])
        np.testing.assert_array_equal(layout.efc_type[fixed], source.efc_type)
        want = dict(efc_J=source.efc_J.reshape(-1, mjm.nv), efc_pos=source.efc_pos, efc_margin=source.efc_margin)
        got = {name: getattr(data, name)[env, fixed] for name in FIELDS}
        testing.assert_fields(got, want, 'constraint_assemble', dtype=data.dtype)
        data.efc_force[env, fixed] = source.efc_force

    force = contact_force(model, data)
    assert force.dtype == data.dtype
    np.testing.assert_array_equal(force[address < 0], 0)
    assert np.all(force[address >= 0, 0] > 0)
    for env, source in enumerate(sources):
        ids = np.arange(source.ncon)
        result = metrics.check_contact_force(mjm, source, force[env, to_slot[env, ids]], data.dtype.name, ids=ids)
        assert result.ok, result.line()


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('cone', 'dim'), [('pyramidal', 1), ('pyramidal', 3), ('elliptic', 3)])
@pytest.mark.parametrize('nenv', [1, 3])
def test_two_point_row_identity(monkeypatch, dtype, cone, dim, nenv):
    from tests.support.mujoco_reference import mjref

    mjm = mujoco.MjModel.from_xml_string(XML.format(cone=cone, dim=dim))
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    pair = (mjm.geom('cap').id, mjm.geom('box').id)
    model = loader.put_model(mjm).cast(dtype)
    params = make_contact_params(model)
    layout = make_contact_layout(model)
    ((_, first, width),) = layout.candidates[*sorted(pair), dim]
    assert first > 0 and width == 2 and layout.ncon_max == layout.ncand
    candidates = first + np.arange(width)
    slots = [slot_of_candidate(layout, dim, index) for index in candidates]
    sources = [mujoco.MjData(mjm) for _ in range(nenv)]
    data = loader.make_data(model, nenv, dtype)
    for step in range(len(FRAMES)):
        for env, source in enumerate(sources):
            _forward(mjm, source, dtype, pair, FRAMES[(step + 2 * env) % len(FRAMES)])
        for name in ('geom_xpos', 'geom_xmat', 'cdof', 'subtree_com'):
            field = getattr(data, name)
            field[:] = np.stack([getattr(source, name) for source in sources]).reshape(field.shape)
        active = contact_assemble.run(model, data)
        valid = active.cand_dist < params.includemargin + params.gap
        data = _contact_compact.compact(model, active, validity=[(slice(None), valid)])
        live = _match(mjm, model, active, sources)
        detected = _match(mjm, model, data, sources, detection=True)
        to_record = np.full_like(data.contact_cand, -1)
        to_slot = np.full((nenv, width), -1, dtype=int)
        for env, source in enumerate(sources):
            mapping = detected[env]
            assert sorted(mapping) == slots[:source.ncon]
            assert sorted(mapping.values()) == list(range(source.ncon))
            assert data.ncon[env] == source.ncon
            assert live[env] == {slot: record for slot, record in mapping.items()
                                 if source.contact.efc_address[record] >= 0}
            expected = np.full(layout.ncon_max, -1)
            for offset, slot in enumerate(slots[:source.ncon]):
                record = mapping[slot]
                if dtype == np.float64:
                    assert record == offset
                to_record[env, slot] = record
                to_slot[env, record] = slot
                expected[slot] = candidates[offset]
            np.testing.assert_array_equal(data.contact_cand[env], expected)
            claimed = to_slot[env, :source.ncon]
            testing.assert_fields({'contact_includemargin': data.contact_includemargin[env, claimed]},
                                  {'contact_includemargin': source.contact.includemargin},
                                  'contact_assemble', dtype=dtype)
            expected[list(mapping.keys() - live[env].keys())] = -1
            np.testing.assert_array_equal(active.contact_cand[env], expected)
        data = _assemble(model, data, dim)
        _check_rows(mjm, model, data, sources, to_record, to_slot)
