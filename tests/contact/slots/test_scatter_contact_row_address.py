"""Dense C contact row addresses exchanged into fixed-slot order.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from neuron_sim.contact.slots.scatter_contact_row_address import scatter_contact_row_address


def test_holes_and_rowless_contact_per_environment():
    addresses = np.array([[0, 4, -1], [3, 7, 11]], dtype=np.int32)
    slot_to_record = np.array([[2, -1, 0, 1], [1, 2, -1, 0]])
    actual = scatter_contact_row_address(addresses, slot_to_record)
    np.testing.assert_array_equal(actual, [[-1, -1, 0, 4], [7, 11, -1, 3]])
    assert actual.dtype == addresses.dtype


def test_cap_drops_source_without_renumbering_rows():
    addresses = np.array([[2, 6, 10, 14]], dtype=np.int32)
    group = (0, np.array([[3, 1]]), np.arange(4)[None, :])
    slots, reverse = contact_group_slot_map([4], 2, [group])
    actual = scatter_contact_row_address(addresses, slots)
    np.testing.assert_array_equal(actual, [[14, 6]])
    np.testing.assert_array_equal(reverse, [[-1, 1, -1, 0]])


def test_no_dense_records():
    slots, _ = contact_group_slot_map([0, 0], 3, [])
    actual = scatter_contact_row_address(np.empty((2, 0), dtype=np.int32), slots)
    np.testing.assert_array_equal(actual, np.full((2, 3), -1))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_same_geom_pair_round_trip_to_c_first_row(dtype):
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <geom type="plane" size="1 1 .125"/><body><freejoint/>
        <geom type="box" size=".25 .25 .125"/></body></worldbody></mujoco>''')
    source = mujoco.MjData(model)
    source.qpos[2] = dtype(.101)
    mujoco.mj_forward(model, source)
    contacts = source.contact
    assert source.ncon == 4 and len(np.unique(contacts.geom, axis=0)) == 1
    corners = [(x > 0, y > 0) for x, y in contacts.pos[:, :2]]
    slot_corners = [(True, True), (False, True), (True, False), (False, False)]
    group = (0, np.array([[corners.index(corner) for corner in slot_corners]]), np.arange(4)[None, :])
    slots, reverse = contact_group_slot_map([source.ncon], 4, [group])
    actual = scatter_contact_row_address(contacts.efc_address[None, :], slots)
    for record, corner in enumerate(corners):
        slot = reverse[0, record]
        assert slot_corners[slot] == corner
        first_row = np.flatnonzero(source.efc_id == record)[0]
        assert actual[0, slot] == contacts.efc_address[record] == first_row
