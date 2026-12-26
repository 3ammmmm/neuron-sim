"""Retire and rebuild the last environment's normal row across a 128-lane boundary."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.contact.contact_row_identity import contact_row_identity
from neuron_sim.constraint.contact_rows.frictionless_slot_row import frictionless_slot_row
from tests.contact.slots.test_mixed_group_forward_records import _frame

XML = '''<mujoco><option jacobian="dense"/>
  <default><geom contype="0" conaffinity="0" size=".25"/></default>
  <worldbody><geom name="left"/><geom name="right" pos="2 0 0"/>
    <body><freejoint/><inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/>
      <geom name="ball" pos="0 .125 0"/></body></worldbody>
  <contact><pair geom1="left" geom2="ball" condim="1" margin=".003"/>
    <pair geom1="right" geom2="ball" condim="1" margin=".007"/></contact></mujoco>'''
FIELDS = ('efc_J', 'efc_pos', 'efc_margin')
CONTACTS = ('contact_geom', 'contact_dist', 'contact_pos', 'contact_frame', 'contact_includemargin')
SEGMENT = 'constraint_contact_frictionless'


def _rows(model, data, address, owners):
    layout = make_constraint_layout(model)
    active = data.contact_cand >= 0
    np.testing.assert_array_equal(address >= 0, active)
    env, packed = np.nonzero(owners >= 0)
    slot = owners[env, packed]
    np.testing.assert_array_equal(active.sum(axis=1), (owners >= 0).sum(axis=1))
    np.testing.assert_array_equal(address[env, slot], packed)
    row = layout.contact_efc_address[slot]
    inputs = ('cdof', 'subtree_com', *CONTACTS)
    live = loader.make_data(model, len(env), data.dtype).replace(**{
        name: getattr(data, name)[env] for name in inputs})
    values = frictionless_slot_row(model, live, slot)
    fields = {name: getattr(data, name).copy() for name in FIELDS}
    for name, value in zip(FIELDS, values, strict=True):
        assert value.dtype == data.dtype
        fields[name][env, row] = value
    mask = np.zeros_like(data.efc_active)
    mask[env, row] = True
    return data.replace(efc_active=mask, efc_type=np.broadcast_to(layout.efc_type, mask.shape),
                        efc_id=np.broadcast_to(layout.efc_id, mask.shape), **fields)


def _check_rows(mjm, sources, data):
    pairs = list(zip(mjm.pair_geom1, mjm.pair_geom2, strict=True))
    expected = np.array([source.nefc for source in sources])
    np.testing.assert_array_equal(data.efc_active.sum(axis=1), expected, err_msg='efc_active')
    env, row = np.nonzero(data.efc_active)
    contacts = [sources[index] for index in env]
    slots = [pairs.index(tuple(source.contact.geom[source.efc_id[0]])) for source in contacts]
    np.testing.assert_array_equal(data.contact_geom[env, slots], [source.contact.geom[0] for source in contacts])
    want = dict(efc_id=np.array(slots), efc_type=np.array([source.efc_type[0] for source in contacts]),
                efc_J=np.stack([source.efc_J for source in contacts]),
                efc_pos=np.array([source.efc_pos[0] for source in contacts]),
                efc_margin=np.array([source.efc_margin[0] for source in contacts]))
    got = {name: getattr(data, name)[env, row] for name in want}
    testing.assert_fields(got, want, SEGMENT, dtype=data.dtype)


@pytest.fixture(params=[np.float32, np.float64])
def sequence(monkeypatch, request):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    dtype = request.param
    mjm = mujoco.MjModel.from_xml_string(XML)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    candidate = {key: start for key, ((_, start, width),) in layout.candidates.items() if width == 1}
    poses = [(2 * (index % 2) + .44 + index / 5000, -.125, .08, 1, 0, 0, 0) for index in range(128)]
    poses.extend([(2.48, -.125, 0, 1, 0, 0, 0), (3., -.125, 0, 1, 0, 0, 0), (2., -.125, .46, 1, 0, 0, 0)])
    states, packed, points = _frame(mjm, model, poses, dtype, candidate)
    assert [state.ncon for state in states] == [1] * 129 + [0, 1]
    assert all(state.nefc == state.ncon for state in states)
    assert not np.array_equal(states[128].contact.pos, states[130].contact.pos)
    assert not np.array_equal(states[128].efc_J, states[130].efc_J)
    data = loader.make_data(model, 129, dtype)
    frames = []
    for tail in (128, 129, 130):
        order = [*range(128), tail]
        sources = [states[index] for index in order]
        records = [packed[index] for index in order]
        candidates = {name: values[order] for name, values in points.items()}
        data = data.replace(**{name: np.stack([getattr(source, name) for source in sources]).astype(dtype)
                               for name in ('cdof', 'subtree_com')})
        types, ids = (np.array([[getattr(source, name)[0] if source.nefc else -1] for source in sources])
                      for name in ('efc_type', 'efc_id'))
        data, address, owners = contact_row_identity(data, layout, 1, 3, candidates, records, types, ids)
        np.testing.assert_array_equal(data.ncon, [source.ncon for source in sources])
        got = {name: getattr(data, name) for name in CONTACTS}
        replay = None
        if dtype == np.float32:
            replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, record)
                      for source, record in zip(sources, records, strict=True)]
        match = metrics.match_contacts(mjm, records, got, 'contact_assemble', metrics.Tolerances.load(),
                                       np.dtype(dtype).name, dtype, replay=replay)
        assert all(check.ok for check in match.results), [check.line() for check in match.results if not check.ok]
        data = _rows(model, data, address, owners)
        _check_rows(mjm, sources, data)
        frames.append((sources, data))
    return mjm, frames


def test_prefix_unchanged(sequence):
    _, frames = sequence
    first = frames[0][1]
    for _, current in frames[1:]:
        for name in ('contact_cand', 'efc_active'):
            np.testing.assert_array_equal(getattr(current, name)[:-1], getattr(first, name)[:-1])
        for mask, names in ((first.contact_cand >= 0, CONTACTS), (first.efc_active, ('efc_id', 'efc_type', *FIELDS))):
            index = np.nonzero(mask[:-1])
            for name in names:
                np.testing.assert_array_equal(getattr(current, name)[index], getattr(first, name)[index])


@pytest.mark.parametrize('step,field', [(1, 'efc_active'), (2, 'efc_J')], ids=['separated', 'recontact'])
def test_reject_stale_row(sequence, step, field):
    mjm, frames = sequence
    sources, current = frames[step]
    stale = {}
    for name in ('efc_active', *FIELDS):
        stale[name] = getattr(current, name).copy()
        stale[name][-1] = getattr(frames[0][1], name)[-1]
    with pytest.raises(AssertionError, match=field):
        _check_rows(mjm, sources, current.replace(**stale))
