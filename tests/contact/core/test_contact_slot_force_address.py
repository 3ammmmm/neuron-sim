"""Trace raw C rows through constraint exchange with the contact-to-slot map supplied."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_contact
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.loader import put_data
from neuron_sim.contact.core.contact_force import contact_force
from tests.support.cases.contact_slot_witness import build_witness


@pytest.fixture(params=[np.float32, np.float64], ids=['float32', 'float64'])
def witness(request, monkeypatch):
    dtype = request.param
    mjm, model, sources, records = build_witness()
    for source in sources:
        source.qpos[:] = (source.qpos + .001 * np.arange(1, mjm.nq + 1)).astype(dtype)
        source.qvel[:] = source.qvel.astype(dtype)
        mujoco.mj_forward(mjm, source)

    starts = make_constraint_layout(model).contact_efc_address
    address = np.full((len(sources), starts.size), -1, dtype=np.int32)
    expected = np.zeros((*address.shape, 6))
    maps = {}
    for env, (source, candidates) in enumerate(zip(sources, records, strict=True)):
        live = sorted((record for record in candidates if record.contact is not None), key=lambda rec: rec.contact)
        assert source.ncon == len(live) == 2
        slots = np.array([record.slot for record in live])
        maps[source] = (slots, np.array([record.candidate for record in live]))
        source.efc_pos[:] = np.arange(1, source.nefc + 1)
        source.efc_force[:] = (1 + env + source.efc_id * len(sources)).astype(dtype)
        for index, record in enumerate(live):
            contact = source.contact[index]
            assert tuple(contact.geom) == record.geom and contact.efc_address >= 0
            address[env, record.slot] = contact.efc_address
            mujoco.mj_contactForce(mjm, source, index, expected[env, record.slot])
        normal = expected[env, slots, 0]
        assert np.all(normal > 0) and normal[0] != normal[1]
    assert not np.array_equal(address[0] < 0, address[1] < 0)
    assert np.any((address[:, :-2] >= 0) & (address[:, 1:-1] < 0) & (address[:, 2:] >= 0))

    original = layout_contact._mapping

    def known_slots(source, layout):
        slots, candidates = maps[source]
        return slots, candidates, original(source, layout)[2]

    monkeypatch.setattr(layout_contact, '_mapping', known_slots)
    return mjm, model, sources, dtype, starts, address, expected


def test_source_row_addresses(witness):
    mjm, model, sources, dtype, starts, address, _ = witness
    data = put_data(mjm, sources, model, dtype)
    np.testing.assert_array_equal(data.efc_pos[:, starts] - 1, address)
    testing.assert_fields({'occupied': data.contact_cand >= 0, 'efc_active': data.efc_active},
                          {'occupied': address >= 0, 'efc_active': np.repeat(address >= 0, 4, axis=1)},
                          'contact_force')


def test_contact_force_at_slot(witness):
    mjm, model, sources, dtype, _, _, expected = witness
    actual = contact_force(model, put_data(mjm, sources, model, dtype))
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual, expected)


def test_reject_exchanged_addresses(witness, monkeypatch):
    mjm, model, sources, dtype, starts, address, expected = witness
    slot_of_contact = layout_contact.slot_of_contact
    monkeypatch.setattr(layout_contact, 'slot_of_contact', lambda *args: slot_of_contact(*args)[::-1])
    data = put_data(mjm, sources, model, dtype)
    wrong = data.efc_pos[:, starts] - 1
    np.testing.assert_array_equal(wrong < 0, address < 0)
    for env in range(len(sources)):
        live = address[env] >= 0
        np.testing.assert_array_equal(wrong[env, live], address[env, live][::-1])
    actual = contact_force(model, data)
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(actual, expected)
