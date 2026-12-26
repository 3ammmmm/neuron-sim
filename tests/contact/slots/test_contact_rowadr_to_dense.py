import mujoco
import numpy as np
import pytest

from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from neuron_sim.contact.slots.contact_rowadr_to_dense import contact_rowadr_to_dense
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.contact.slots.scatter_contact_row_address import scatter_contact_row_address
from neuron_sim.types import ConeType


def test_dropped_padded_and_rowless_records():
    address = np.array([[23, -1], [7, 13]], dtype=np.int32)
    reverse = np.array([[1, -1, 0], [0, 1, -1]])
    dense = contact_rowadr_to_dense(address, reverse)
    np.testing.assert_array_equal(dense, [[-1, -1, 23], [7, 13, -1]])
    assert dense.dtype == address.dtype


def test_no_slots():
    dense = contact_rowadr_to_dense(np.empty((2, 0), dtype=np.int32), np.full((2, 3), -1))
    np.testing.assert_array_equal(dense, np.full((2, 3), -1))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_c_force_intervals_across_frames(dtype):
    bodies = ''.join(f'<body pos="{index} 0 .125"><joint type="slide" axis="0 0 1" frictionloss="1"/>'
                     f'<geom name="ball{index}" size=".25" priority="1" condim="{dim}"/></body>'
                     for index, dim in enumerate((1, 3, 4)))
    model = mujoco.MjModel.from_xml_string(f'<mujoco><option cone="pyramidal"/><worldbody>'
                                           f'<geom type="plane" size="4 4 .125"/>{bodies}</worldbody></mujoco>')
    sources = [mujoco.MjData(model) for _ in range(2)]
    geom_slot = {model.geom(f'ball{index}').id: 2 - index for index in range(3)}
    for lifted in [([1], [0]), ([0, 1], [0])]:
        local = np.full((2, 3), -1, dtype=np.int32)
        for env, source in enumerate(sources):
            source.qpos[:] = 0
            source.qpos[lifted[env]] = dtype(.57)
            mujoco.mj_forward(model, source)
            for record, contact in enumerate(source.contact):
                local[env, geom_slot[contact.geom2]] = record
        counts = [source.ncon for source in sources]
        assert counts == [3 - len(indices) for indices in lifted]
        slots, reverse = contact_group_slot_map(counts, 3, [(0, local, np.tile(np.arange(max(counts)), (2, 1)))])
        expected = np.full(reverse.shape, -1, dtype=np.int32)
        dims = np.zeros_like(expected)
        for env, source in enumerate(sources):
            expected[env, :source.ncon] = source.contact.efc_address
            dims[env, :source.ncon] = source.contact.dim
        fixed = scatter_contact_row_address(expected, slots)
        dense = contact_rowadr_to_dense(fixed, reverse)
        np.testing.assert_array_equal(dense, expected)
        spans = fixed_slot_force_span(dims, dense, reverse >= 0, ConeType.PYRAMIDAL)
        for env, source in enumerate(sources):
            force = (100 * env + np.arange(source.nefc)).astype(dtype)
            source.efc_force[:] = force
            for record, (start, stop) in enumerate(spans[env, :source.ncon]):
                rows = np.flatnonzero((source.efc_type >= int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)) &
                                      (source.efc_id == record))
                np.testing.assert_array_equal(force[start:stop], source.efc_force[rows])
