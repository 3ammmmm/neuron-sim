"""Replayable contact slot retirement frames, using the slot layout and the row reference."""

from dataclasses import dataclass

import mujoco
import numpy as np
import pytest

from tests.support.cases.contact_slot_witness import build_witness
from tests.scenarios.test_contact_slot_row_owner import assert_row_owners, contact_row_owners


@dataclass
class Frame:
    source: mujoco.MjData
    slots: tuple
    valid: np.ndarray
    owners: dict


def _frame(source, candidates):
    by_geom = {tuple(sorted(record.geom)): record.slot for record in candidates}
    slots = tuple(by_geom[tuple(sorted(contact.geom))] for contact in source.contact)
    valid = np.zeros(len(candidates), dtype=bool)
    valid[list(slots)] = True
    return Frame(source, slots, valid, contact_row_owners(source, candidates))


def build_frames(dtype):
    """Return (MjModel, typed Model, (initial, retirement)); slots are indexed by C contact ID."""
    mjm, model, sources, records = build_witness()
    initial = sources[0].qpos.copy()
    initial[1:] = (.013, -.027)
    retirement = initial.copy()
    retirement[1] = .5
    frames = []
    for qpos in (initial, retirement):
        source = mujoco.MjData(mjm)
        source.qpos[:] = qpos.astype(dtype)
        source.qvel[:] = np.array([0., .017, -.031]).astype(dtype)
        mujoco.mj_forward(mjm, source)
        frames.append(_frame(source, records[0]))
    return mjm, model.cast(dtype), tuple(frames)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('index', [0, 1], ids=['initial', 'retirement'])
def test_contact_frame(dtype, index):
    mjm, _, frames = build_frames(dtype)
    frame = frames[index]
    source = frame.source
    balls = tuple(range(1, mjm.ngeom))
    active = balls[1 + index:]
    assert len(active) == source.ncon == 2 - index
    assert {tuple(contact.geom) for contact in source.contact} == {(0, ball) for ball in active}
    np.testing.assert_array_equal(frame.valid, [ball in active for ball in balls])

    expected = {}
    jacobian = source.efc_J.reshape(source.nefc, mjm.nv)
    assert len(frame.slots) == source.ncon
    for contact_id, contact in enumerate(source.contact):
        slot = balls.index(contact.geom[1])
        assert frame.slots[contact_id] == slot
        rows = np.flatnonzero(source.efc_id == contact_id)
        assert len(rows) == 4
        for offset, row in enumerate(rows):
            expected[slot, source.efc_type[row], offset] = jacobian[row]
    assert len(expected) == source.nefc
    assert_row_owners({key: value.astype(dtype) for key, value in frame.owners.items()}, expected, dtype)
