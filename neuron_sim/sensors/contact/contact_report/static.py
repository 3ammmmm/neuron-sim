"""Private output ports of a read-only solved-frame query."""

from dataclasses import dataclass
from operator import index

import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.types import Binding

STAGES = ('mj_forward',)
BINDING = Binding('contact_report', ('overflow_count', 'contact_cand', 'contact_geom', 'contact_pos',
                  'contact_frame', 'contact_dist', 'contact_dim', 'contact_friction', 'contact_adhesion',
                  'efc_active', 'efc_force'),
                  ('total_count', 'count', 'overflow', 'assembly_overflow', 'slot', 'geom', 'pos', 'normal',
                   'force', 'net_force'))


@dataclass(frozen=True)
class ContactReport:
    """Dense records, -1 identities and zero vectors after count.

    total_count includes present contacts without rows. overflow is the number omitted
    by this query; assembly_overflow is the separate cumulative upstream loss counter.
    World normal points from geom[...,0] to geom[...,1]. World force acts on the latter.
    net_force includes only returned records, in requested geometry order. Reduced
    capacity selects smallest distance first, breaking ties by fixed slot; full
    capacity uses fixed-slot order.
    """

    total_count: np.ndarray
    count: np.ndarray
    overflow: np.ndarray
    assembly_overflow: np.ndarray
    slot: np.ndarray
    geom: np.ndarray
    pos: np.ndarray
    normal: np.ndarray
    force: np.ndarray
    net_force: np.ndarray


def query(model, geom_ids, capacity):
    slots = make_contact_layout(model).ncon_max
    limit = slots if capacity is None else index(capacity)
    if limit < 0:
        raise ValueError('negative contact capacity')
    ids = tuple(range(model.ngeom)) if geom_ids is None else tuple(map(index, geom_ids))
    if any(not 0 <= geom < model.ngeom for geom in ids) or len(set(ids)) != len(ids):
        raise ValueError('expected distinct model geometry ids')
    return ids, min(limit, slots)


def outputs(limit, ids, dtype):
    shapes = ((), (), (), (), (limit,), (limit, 2), *((limit, 3),) * 3, (len(ids), 3))
    return {name: (shape, np.dtype(np.int32 if ordinal < 6 else dtype))
            for ordinal, (name, shape) in enumerate(zip(BINDING.writes, shapes, strict=True))}
