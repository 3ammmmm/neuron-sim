"""Test helper: import the contacts of one forwarded MuJoCo environment into a single-environment Data."""

from collections import defaultdict

import mujoco
import numpy as np

from neuron_sim import ops
from neuron_sim.runtime import flags, loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.slots.contact_import_frame import contact_import_frame
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from neuron_sim.contact.slots.multirecord_slot_map import _assignment, _points
from neuron_sim.types import GeomType
from tests.support import fixtures as testing
from tests.contact.slots.test_capped_contact_import import FIELDS

_FIELDS = ('geom', 'dim', 'dist', 'pos', 'frame', 'includemargin', 'friction', 'solref',
           'solreffriction', 'solimp', 'efc_address')


def _candidate_ids(model, data, source, layout, records, active):
    by_pair = defaultdict(list)
    for row in np.flatnonzero(active):
        by_pair[(*sorted(records['geom'][row]), records['dim'][row])].append(row)

    result = np.full(len(active), -1, np.int32)
    points = {}
    for key, rows in by_pair.items():
        entries = layout.candidates[key]
        ids = np.array([idx for _, start, width in entries for idx in range(start, start + width)])
        if len(rows) > len(ids):
            order = np.argsort(records['dist'][rows].astype(data.dtype), kind='stable')
            rows = np.asarray(rows)[order[:len(ids)]]
        if len(ids) == 1:
            result[rows] = ids[0]
            continue
        family = layout.families[layout.pair_family[entries[0][0]]].name
        if family not in points:
            pose = data.replace(geom_xpos=source.geom_xpos[None].astype(data.dtype),
                                geom_xmat=source.geom_xmat.reshape(1, -1, 3, 3).astype(data.dtype))
            manifold = ops.locate(f'narrowphase_{family}', 'reference').candidates(model, pose)
            points[family] = {field: getattr(manifold, 'cand_' + field)[0] for field in ('dist', 'pos', 'frame')}
        delta = _points(records, rows)[:, None] - _points(points[family], ids)
        costs = np.zeros((len(ids), len(ids)))
        costs[:len(rows)] = np.linalg.norm(delta, axis=-1)
        result[rows] = ids[list(_assignment(costs)[:len(rows)])]
    return result


def contact_import_env(model, data, source):
    """Import source (MjData after mj_forward) into a single-environment Data.

    Return (updated Data, C efc_address[1, slot], translated efc_id[1, C row]).
    Rows keep their original order; -1 denotes an empty address or dropped contact.
    The destination supplies precision and inactive defaults; neither input is mutated.
    """
    if data.nenv != 1:
        raise ValueError('contact_import_env requires a single-environment destination')
    if np.any(model.geom_type == GeomType.HFIELD):
        raise NotImplementedError('height-field contact exchange is not supported')
    layout = make_contact_layout(model)
    contact = source.contact
    records = {field: getattr(contact, field) for field in _FIELDS}
    active = records['dist'] < records['includemargin']
    candidate = _candidate_ids(model, data, source, layout, records, active)
    dims = np.empty(layout.ncand, dtype=np.int32)
    for (*_, dim), entries in layout.candidates.items():
        for _, start, width in entries:
            dims[start:start + width] = dim
    to_record = np.full_like(data.contact_cand, -1)
    for dim in np.unique(dims):
        slots = np.flatnonzero(layout.contact_dim == dim)
        group = np.flatnonzero(dims == dim)
        rows = np.flatnonzero((records['dim'] == dim) & (candidate >= 0))
        if len(slots) == len(group):
            to_record[0, slots[np.searchsorted(group, candidate[rows])]] = rows
        else:
            order = np.argsort(records['dist'][rows].astype(data.dtype), kind='stable')[:len(slots)]
            to_record[0, slots[:len(order)]] = rows[order]

    slots = np.flatnonzero(to_record[0] >= 0)
    kept = to_record[0, slots]
    to_slot = np.full((1, source.ncon), -1, np.int32)
    to_slot[0, kept] = slots
    slot_ids = np.full_like(data.contact_cand, -1)
    slot_ids[0, slots] = candidate[kept]
    updated, address = contact_import_frame(data.replace(contact_cand=slot_ids), [records], to_record,
                                            to_slot, layout.contact_dim)
    solreffriction = data.contact_solreffriction.copy()
    solreffriction[0, slots] = records['solreffriction'][kept]
    updated = updated.replace(contact_solreffriction=solreffriction)
    dropped = np.count_nonzero(active) - len(kept)
    if dropped:
        counts = data.overflow_count.copy()
        counts[0, flags.counter_index('contact_overflow')] += dropped
        updated = updated.replace(overflow_count=counts, flags=data.flags | (1 << flags.bit('CONTACT_OVERFLOW')))
    return updated, address, contact_row_id_exchange(source.efc_type[None], source.efc_id[None], to_slot)


def _prepare(monkeypatch, mjm, dtype):
    from tests.support.mujoco_reference import mjref

    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    return mjm, mujoco.MjData(mjm), model, loader.make_data(model, 1, dtype)


def _compare(source, data, address, slots, records, segment):
    actual = {'contact_' + field: getattr(data, 'contact_' + field)[0, slots] for field in FIELDS}
    want = {'contact_' + field: getattr(source.contact, field)[records] for field in FIELDS}
    want['contact_frame'] = want['contact_frame'].reshape(-1, 3, 3)
    actual['contact_efc_address'] = address[0, slots]
    want['contact_efc_address'] = source.contact.efc_address[records]
    testing.assert_fields(actual, want, segment, dtype=data.dtype)
