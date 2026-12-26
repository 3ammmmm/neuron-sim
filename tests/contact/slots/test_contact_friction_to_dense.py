import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.slots.contact_friction_to_dense import contact_friction_to_dense
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from tests.contact.hfield.test_contact_group_slot_map import _group
from tests.support.cases.contact_slot_witness import build_witness


def _check(actual, expected, dtype):
    for rows, markers in zip(actual, expected, strict=True):
        testing.assert_fields({'contact_friction': rows}, {'contact_friction': markers},
                              'contact_assemble', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_current_frame_and_holes(dtype):
    mjm, model, sources, records = build_witness()
    layout = make_contact_layout(model)
    geom_to_slot = {record.geom: record.slot for record in records[0]}
    field = np.arange(30, dtype=dtype).reshape(2, 3, 5)
    for frame in range(2):
        for source in sources:
            if frame:
                source.qpos[:] = np.roll(source.qpos, 1)
            mujoco.mj_kinematics(mjm, source)
            source.geom_xpos[:] = source.geom_xpos.astype(dtype)
            source.geom_xmat[:] = source.geom_xmat.astype(dtype)
            mujoco.mj_collision(mjm, source)
        counts = [source.ncon for source in sources]
        group = _group(layout, sources, None, 3, 3)
        _, record_to_slot = contact_group_slot_map(counts, layout.ncon_max, [group])
        expected = []
        poisoned = field.copy()
        for env, source in enumerate(sources):
            slots = [geom_to_slot[tuple(contact.geom)] for contact in source.contact]
            hole = (env + frame) % 3
            assert sorted(slots) == sorted({0, 1, 2} - {hole})
            poisoned[env, hole] = np.nan
            expected.append(np.array([15 * env + 5 * slot + np.arange(5) for slot in slots], dtype=dtype))
        _check(contact_friction_to_dense(field, record_to_slot), expected, dtype)
        _check(contact_friction_to_dense(poisoned, record_to_slot), expected, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reordered_full_slots_and_empty_environment(dtype):
    field = np.arange(30, dtype=dtype).reshape(2, 3, 5)
    record_to_slot = np.array([[2, -1, 0, 1], [-1, -1, -1, -1]], dtype=np.int32)
    expected = [np.array([[10, 11, 12, 13, 14], [0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], dtype=dtype),
                np.empty((0, 5), dtype=dtype)]
    _check(contact_friction_to_dense(field, record_to_slot), expected, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_no_c_records(dtype):
    field = np.full((1, 3, 5), np.nan, dtype=dtype)
    result = contact_friction_to_dense(field, np.empty((1, 0), dtype=np.int32))
    _check(result, [np.empty((0, 5), dtype=dtype)], dtype)
