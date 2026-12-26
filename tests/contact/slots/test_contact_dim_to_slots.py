"""Packed contact dimensions in fixed-slot order, from hand-made maps and from current C records.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.slots.contact_dim_to_slots import contact_dim_to_slots
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from tests.contact.hfield.test_contact_group_slot_map import _group
from tests.support.cases.contact_slot_witness import build_witness


def test_map_not_layout_is_source_for_live_slots():
    packed = np.array([[1, 6, 4], [3, 1, 6]], dtype=np.int32)
    mapping = np.array([[2, -1, 0], [1, 0, 2]])
    actual = contact_dim_to_slots(packed, mapping, np.array([6, 3, 4]))
    np.testing.assert_array_equal(actual, [[4, 3, 1], [1, 3, 6]])
    assert actual.dtype == packed.dtype


def test_empty_record_axis():
    actual = contact_dim_to_slots(np.empty((2, 0), dtype=np.int32), np.full((2, 3), -1), [1, 4, 6])
    np.testing.assert_array_equal(actual, [[1, 4, 6], [1, 4, 6]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_current_c_records(dtype):
    mjm, _, sources, candidates = build_witness()
    mjm.geom_condim[[1, 3]] = 6
    layout = make_contact_layout(loader.put_model(mjm).cast(dtype))
    ordered = sorted(candidates[0], key=lambda rec: (mjm.geom_condim[rec.geom[1]], rec.candidate))
    previous = None
    for raised in ((0, 2), (2, 2)):
        for source, joint in zip(sources, raised, strict=True):
            source.qpos[:] = np.asarray([.03125] * 3, dtype=dtype)
            source.qpos[joint] = dtype(.5)
            mujoco.mj_forward(mjm, source)
        counts = [source.ncon for source in sources]
        assert counts == [2, 2]
        groups = [_group(layout, sources, None, dim, fixed=dim) for dim in np.unique(layout.contact_dim)]
        mapping, _ = contact_group_slot_map(counts, layout.ncon_max, groups)
        packed = np.stack([source.contact.dim for source in sources])
        actual = contact_dim_to_slots(packed, mapping, layout.contact_dim)

        for env, source in enumerate(sources):
            by_geom = {tuple(contact.geom): row for row, contact in enumerate(source.contact)}
            for slot, candidate in enumerate(ordered):
                row = by_geom.get(candidate.geom, -1)
                assert mapping[env, slot] == row
                assert actual[env, slot] == (source.contact[row].dim if row >= 0 else layout.contact_dim[slot])

        if previous is None:
            assert packed[1, 0] != actual[1, 0] and mapping[1, 0] >= 0
            assert packed[0, mapping[1, 0]] != actual[0, 0] and mapping[0, 0] >= 0
        else:
            old_map, old_dim = previous
            assert packed[0, old_map[0, 0]] != actual[0, 0] and mapping[0, 0] >= 0
            retired = (old_map[0] >= 0) & (mapping[0] < 0)
            assert retired.sum() == 1
            np.testing.assert_array_equal(actual[0, retired], layout.contact_dim[retired])
            np.testing.assert_array_equal(mapping[1], old_map[1])
            np.testing.assert_array_equal(actual[1], old_dim[1])
        previous = mapping, actual
