"""Ellipsoid pair candidates for standalone queries and contact assembly."""

import nki.language as nl

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.narrowphase import seven_family_dispatch as dispatch
from neuron_sim.contact.narrowphase.ellipsoid_ellipsoid_pair import execute_ops as execute_ops
from neuron_sim.contact.narrowphase.narrowphase_ellipsoid_ellipsoid.static import BINDING

_FAMILY = BINDING.segment.removeprefix('narrowphase_')


def emit(cx, model, constants=None):
    """The record writer owns validity, not the assembly's broadphase mask."""
    layout = make_contact_layout(model)
    if not any(family.name == _FAMILY for family in layout.families):
        return dispatch.emit(cx, model, _FAMILY)
    public = cx.fields.get('pair_hit')
    local = cx.temp(layout.npair, 1, nl.int32)
    cx.fields['pair_hit'] = local
    try:
        return dispatch.emit(cx, model, _FAMILY)
    finally:
        if public is None:
            del cx.fields['pair_hit']
        else:
            cx.fields['pair_hit'] = public
        cx.release(local)


def build(m, G=1):
    return dispatch.build(m, G, family=_FAMILY)


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
