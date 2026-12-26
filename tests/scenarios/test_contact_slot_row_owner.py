"""Row reference for the dense, uncapped, single-point witness."""

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from tests.support.cases.contact_slot_witness import build_witness


def contact_row_owners(source, candidates):
    """Map (fixed slot, C row family, local row) to a copy of the C Jacobian row."""
    slots = {tuple(sorted(record.geom)): record.slot for record in candidates}
    assert len(slots) == len(set(slots.values())) == len(candidates)
    jacobian = source.efc_J.reshape(source.nefc, source.qvel.size)
    owners = {}
    for contact_id, contact in enumerate(source.contact):
        slot = slots.pop(tuple(sorted(contact.geom)))
        start = contact.efc_address
        if start < 0:
            continue
        for offset in range(2 * (contact.dim - 1)):
            row = start + offset
            assert source.efc_id[row] == contact_id
            family = source.efc_type[row]
            assert family == mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL
            owners[slot, family, offset] = jacobian[row].copy()
    assert len(owners) == source.nefc
    return owners


def assert_row_owners(got, want, dtype):
    """Require the exact active row identities before comparing the aligned values."""
    assert got.keys() == want.keys(), 'row owners'
    keys = sorted(want)
    testing.assert_fields({'efc_J': np.stack([got[key] for key in keys])},
                         {'efc_J': np.stack([want[key] for key in keys])},
                         'constraint_contact_pyramidal', dtype=dtype)


@pytest.fixture(params=[np.float32, np.float64], ids=['float32', 'float64'])
def witness(request):
    dtype = request.param
    mjm, _, sources, records = build_witness()
    for source in sources:
        source.qpos[:] = source.qpos.astype(dtype)
        source.qvel[:] = source.qvel.astype(dtype)
    return dtype, testing.staged(mjm, sources, 'mj_forward'), records


def test_c_row_owners(witness):
    dtype, sources, records = witness
    for source, candidates in zip(sources, records, strict=True):
        owners = contact_row_owners(source, candidates[::-1])
        expected = {}
        jacobian = source.efc_J.reshape(source.nefc, -1)
        for record in candidates:
            if record.contact is None:
                assert not any(slot == record.slot for slot, _, _ in owners)
                continue
            assert tuple(source.contact[record.contact].geom) == record.geom
            assert len(record.source_rows) == len(record.rows)
            for offset, row in enumerate(record.source_rows):
                assert source.efc_id[row] == record.contact
                expected[record.slot, source.efc_type[row], offset] = jacobian[row]
        assert len(expected) == source.nefc
        assert_row_owners({key: value.astype(dtype) for key, value in owners.items()}, expected, dtype)


def test_reject_rows_in_preceding_hole(witness):
    dtype, sources, records = witness
    for source, candidates in zip(sources, records, strict=True):
        want = contact_row_owners(source, candidates)
        hole, = (record.slot for record in candidates if record.contact is None)
        following = min(slot for slot, _, _ in want if slot > hole)
        wrong = {(hole if slot == following else slot, family, offset): value.astype(dtype)
                 for (slot, family, offset), value in want.items()}
        assert len(wrong) == len(want) == source.nefc
        with pytest.raises(AssertionError, match='row owners'):
            assert_row_owners(wrong, want, dtype)


def test_reject_swapped_environments(witness):
    dtype, sources, records = witness
    owners = [contact_row_owners(source, candidates) for source, candidates in zip(sources, records, strict=True)]
    for want, other in zip(owners, reversed(owners), strict=True):
        wrong = {key: value.astype(dtype) for key, value in zip(other, want.values(), strict=True)}
        assert len(wrong) == len(want)
        with pytest.raises(AssertionError, match='row owners'):
            assert_row_owners(wrong, want, dtype)
