"""Resident NKI counterpart of the reference height-field/convex contact route."""

from neuron_sim.contact.hfield import hfield_interval_store as _hfield_interval_store
from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere.kernel import _frame


def emit(cx, layout, pair, records, cand_dist, cand_pos, cand_frame):
    """Update one pair in place. Input records must not alias the caller's tables."""
    if not 0 <= pair < layout.npair or layout.families[layout.pair_family[pair]].name != 'hfield_convex':
        raise ValueError('expected a height-field/convex pair index')
    key = (*sorted(layout.pair_geom[pair]), layout.pair_dim[pair])
    for entry in layout.candidates[key]:
        if entry[0] == pair:
            _, start, width = entry
            break
    else:
        raise ValueError('pair has no candidate interval')

    valid, dist, pos, normal = records
    if normal.shape != (width, 3):
        raise ValueError('expected one normal per reserved prism')
    frame = cx.temp(width, 9)
    if width:
        _frame(cx, normal, frame)
    _hfield_interval_store.emit(cx, cand_dist, cand_pos, cand_frame, (start, width), valid, dist, pos, frame)
    cx.release(frame)
