"""Model-only data for static-pose broadphase."""

import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Binding, EnableBit, GeomType

BINDING = Binding('broadphase', ('geom_xpos', 'geom_xmat'), ('pair_hit', 'broadphase_geom'))
STAGES = ('mj_kinematics',)


def _build(model):
    if model.opt.enableflags & EnableBit.SPECULATIVE:
        raise NotImplementedError('broadphase: speculative collision detection')
    layout = make_contact_layout(model)
    params = make_contact_params(model)
    first_slots = np.empty(layout.npair, dtype=np.intp)
    for entries in layout.candidates.values():
        for pair, start, _ in entries:
            first_slots[pair] = start
    margin = params.includemargin[first_slots] + params.gap[first_slots]
    first, second = layout.pair_geom.T
    plane = model.geom_type[first] == GeomType.PLANE
    hfield = model.geom_type[first] == GeomType.HFIELD
    radius = model.geom_rbound[first] + model.geom_rbound[second] + margin
    for array in (plane, hfield, margin, radius):
        array.flags.writeable = False
    return layout.pair_geom, plane, hfield, margin, radius


def tables(model):
    return model.cache(('broadphase', 'tables'), lambda: _build(model))


def squared_limit(radius):
    """Largest nonnegative float32 whose correctly rounded sqrt passes (or -1)."""
    low = np.zeros(radius.shape, np.uint32)
    high = np.full_like(low, np.float32(np.inf).view(np.uint32))
    while np.any(low < high):
        mid = low + (high - low + 1) // 2
        accept = np.sqrt(mid.view(np.float32)) <= radius
        high = np.where((low < high) & ~accept, mid - 1, high)
        low = np.where(accept, mid, low)
    return np.where(radius >= 0, low.view(np.float32), np.float32(-1))


def coefficients(model):
    pairs, plane, _, margin, radius = tables(model)
    limit = np.where(plane, model.geom_rbound[pairs[:, 1]] + margin, squared_limit(radius))
    return model.geom_aabb, np.column_stack((margin, limit)), pairs
