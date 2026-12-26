"""Dispatch sphere–ellipsoid queries and scatter their pair-local candidates."""

import numpy as np

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_sphere_ellipsoid.static import BINDING
from neuron_sim.contact.narrowphase.sphere_ellipsoid_contacts import _contacts
from neuron_sim.contact.narrowphase.sphere_ellipsoid_epa import sphere_ellipsoid_epa
from neuron_sim.contact.narrowphase.sphere_ellipsoid_libccd import sphere_ellipsoid_libccd
from neuron_sim.types import Data, DisableBit, Model

_FIELDS = BINDING.writes


def _queries(model, data, sphere, ellipsoid, margin):
    opt = model.opt
    center, origin = data.geom_xpos[:, sphere], data.geom_xpos[:, ellipsoid]
    rotation = data.geom_xmat[:, ellipsoid]
    radius, axes = model.geom_size[sphere, 0], model.geom_size[ellipsoid]
    if opt.disableflags & DisableBit.NATIVECCD:
        yield slice(None), sphere_ellipsoid_libccd(
            center, data.geom_xmat[:, sphere], model.geom_size[sphere], origin, rotation, axes,
            margin=margin, ccd_iterations=opt.ccd_iterations, ccd_tolerance=opt.ccd_tolerance)
        return

    local = np.einsum('bij,bi->bj', rotation, center - origin) / axes
    deep = np.sum(local * local, axis=-1) < 1
    outside = np.flatnonzero(~deep)
    if outside.size:
        *record, near = _contacts(radius, axes, center[outside], origin[outside], rotation[outside], opt, margin)
        deep[outside[near]] = True
        yield outside[~near], tuple(field[~near] for field in record)
    if deep.any():
        # Zero-margin EPA, as on the device: inflating both shapes by the margin moves the depth by the
        # margin along the same normal, so the distance is the same; every deep pose penetrates.
        yield deep, sphere_ellipsoid_epa(center[deep], radius, origin[deep], rotation[deep], axes,
                                         iterations=opt.ccd_iterations, tolerance=opt.ccd_tolerance,
                                         interior=np.ones(int(deep.sum()), bool))


def run(m: Model, d: Data) -> Data:
    model = m.cast(d.dtype)
    layout = make_contact_layout(model)
    family = next((group for group in layout.families if group.name == 'sphere_ellipsoid'), None)
    if family is None:
        return d
    params = make_contact_params(model)
    hit, distance, position, frame = (getattr(d, name).copy() for name in _FIELDS)
    for offset, (sphere, ellipsoid) in enumerate(layout.pair_geom[family.pairs]):
        slot = family.slots.start + offset
        margin = params.margin[slot] + params.gap[slot]
        inactive = max(CONTACT_INACTIVE_DIST, params.includemargin[slot])
        for rows, (valid, dist, pos, axes) in _queries(model, d, sphere, ellipsoid, margin):
            hit[rows, family.pairs.start + offset] = valid
            distance[rows, slot] = np.where(valid, dist, inactive)
            position[rows, slot] = np.where(valid[:, None], pos, 0)
            frame[rows, slot] = np.where(valid[:, None, None], axes, 0)
    return d.replace(pair_hit=hit, cand_dist=distance, cand_pos=position, cand_frame=frame)


candidates = run
