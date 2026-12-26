"""Standalone sphere_ellipsoid segment using the shared candidate emitter."""

import nki
import nki.language as nl

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.narrowphase import seven_family_dispatch as dispatch
from neuron_sim.contact.narrowphase import sphere_ellipsoid_candidates as candidates
from neuron_sim.contact.narrowphase.narrowphase_sphere_ellipsoid.static import BINDING

_FAMILY = BINDING.segment.removeprefix('narrowphase_')


def emit(cx, model, constants=None):
    """Keep the record store's local validity separate from broadphase hits."""
    layout = make_contact_layout(model)
    family = next((entry for entry in layout.families if entry.name == _FAMILY), None)
    if family is None:
        return dispatch.emit(cx, model, _FAMILY)
    public = cx.fields.get('pair_hit')
    local = cx.temp(layout.npair, 1, nl.int32)
    cx.fields['pair_hit'] = local
    try:
        cx.issue('fill', local, local, 0.)
        for name in ('cand_dist', 'cand_pos', 'cand_frame'):
            rows = cx.fields[name].rows(family.slots.start, family.slots.stop - family.slots.start)
            cx.issue('fill', rows, rows, CONTACT_INACTIVE_DIST if name == 'cand_dist' else 0.)
        return dispatch.emit(cx, model, _FAMILY)
    finally:
        if public is None:
            del cx.fields['pair_hit']
        else:
            cx.fields['pair_hit'] = public
        cx.release(local)


def execute_ops(slots, ops):
    for instruction in ops:
        if instruction[0] == 'mpr_loop':
            return candidates.legacy.execute_ops(slots, ops)
    return candidates.deep.execute_ops(slots, ops)


def build(m, G=1):
    kernel = dispatch.build(m, G, family=_FAMILY)
    if not isinstance(kernel.function, nki.Kernel):
        raise TypeError(f'{BINDING.segment} requires a compiled NKI entry')
    return kernel


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
