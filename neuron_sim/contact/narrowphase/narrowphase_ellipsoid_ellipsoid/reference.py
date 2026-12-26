"""Scatter native CCD ellipsoid contacts into their fixed candidate slots."""

import numpy as np

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_ellipsoid_ellipsoid.static import BINDING
from neuron_sim.contact.narrowphase.ellipsoid_ellipsoid_contacts import contacts
from neuron_sim.types import Data, Model

_FIELDS = BINDING.writes


def candidates(m: Model, d: Data) -> Data:
    """Penetrating pairs only: a nonzero margin or gap on any ellipsoid pair raises NotImplementedError."""
    model = m.cast(d.dtype)
    layout = make_contact_layout(model)
    family = next((group for group in layout.families if group.name == 'ellipsoid_ellipsoid'), None)
    if family is None:
        return d
    params = make_contact_params(model)
    if np.any(params.margin[family.slots]) or np.any(params.gap[family.slots]):
        raise NotImplementedError('ellipsoid_ellipsoid requires zero margin and gap')
    hit, distance, position, frame = (getattr(d, name).copy() for name in _FIELDS)
    for offset, (first, second) in enumerate(layout.pair_geom[family.pairs]):
        valid, dist, pos, axes = contacts(model.geom_size[first], model.geom_size[second],
                                          d.geom_xpos[:, first], d.geom_xmat[:, first],
                                          d.geom_xpos[:, second], d.geom_xmat[:, second], model.opt)
        slot = family.slots.start + offset
        hit[:, family.pairs.start + offset] = valid
        distance[:, slot] = np.where(valid, dist, CONTACT_INACTIVE_DIST)
        position[:, slot] = np.where(valid[:, None], pos, 0)
        frame[:, slot] = np.where(valid[:, None, None], axes, 0)
    return d.replace(pair_hit=hit, cand_dist=distance, cand_pos=position, cand_frame=frame)


run = candidates
