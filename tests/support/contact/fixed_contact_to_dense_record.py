"""Export retained contact records from one fixed-slot frame.

Test oracle: it reads a fixed-slot Data back into per-environment records in original
C row order, so tests can compare what an import kept against the C contacts.
"""

import mujoco
import numpy as np

from neuron_sim.contact.slots.gather_contact_geometry import gather_contact_geometry
from tests.support import fixtures as testing

CONTACT = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)


def fixed_contact_to_dense_record(data, efc_address, slot_to_record, record_to_slot):
    """Return per-environment contact_* fields and efc_address in original C row order.

    efc_address contains the C row starts by slot, as returned by contact_import_frame.
    Both maps must describe the same frame. Dropped rows and batch padding are omitted.
    """
    if efc_address.shape != data.contact_cand.shape:
        raise ValueError('expected one efc_address per fixed slot')
    records = gather_contact_geometry(data, slot_to_record, record_to_slot)
    for env, (record, reverse) in enumerate(zip(records, record_to_slot, strict=True)):
        slots = reverse[reverse >= 0]
        for field in ('contact_friction', 'contact_solref', 'contact_solimp', 'contact_includemargin', 'contact_dim'):
            record[field] = getattr(data, field)[env, slots]
        record['efc_address'] = efc_address[env, slots]
    return records


def _check(actual, snapshot, rows, dtype):
    """Assert exported records equal the C snapshot rows, field by field.

    snapshot maps C contact field names (and efc_address) to per-record arrays;
    rows selects the records the export must hold, in order.
    """
    expected = {('contact_' + field if field != 'efc_address' else field): values[rows]
                for field, values in snapshot.items()}
    expected['contact_frame'] = expected['contact_frame'].reshape(-1, 3, 3)
    assert actual.keys() == expected.keys()
    testing.assert_fields(actual, expected, 'contact_assemble', dtype=dtype)


def _check_export(mjm, source, exported, capped, slot_geom, dtype, table):
    """Check one environment's export against the C contacts a capped group keeps.

    Returns the C record indices that were kept, in C order.
    """
    # Imported here: these test modules import this one at load time.
    from tests.contact.slots.test_capped_contact_import_behaviour import _retained
    from tests.contact.slots.test_contact_import_frame import FIELDS
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    records = mjref.contacts(mjm, source)
    keep = _retained(records, capped, slot_geom, dtype)
    assert records['active'].all() and len(keep) == source.ncon - 1 == 3
    _check(exported, {name: records[name] for name in FIELDS}, keep, dtype)
    expected = {name: values[keep] for name, values in records.items()}
    got = {name: values[None] for name, values in exported.items()}
    replay = None
    if dtype == np.float32:
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, records)]
    match = metrics.match_contacts(mjm, [expected], got, 'contact_assemble', table,
                                   np.dtype(dtype).name, dtype, pointwise=True, replay=replay)
    assert all(item.ok for item in match.results), [item.line() for item in match.results if not item.ok]
    assert match.count == len(keep)
    return keep
