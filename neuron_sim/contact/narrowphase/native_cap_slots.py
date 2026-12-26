"""Write native cylinder cap candidates without compacting the resident table."""

from operator import index

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.narrowphase import native_cap_manifold as _native_cap_manifold
from neuron_sim.contact.narrowphase.native_cap_manifold import execute_ops as execute_ops
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _masked_write

OPERATOR = Operator(
    name="native_cap_slots",
    summary="Write the native cylinder cap candidates of one pair into its four resident slots.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, cand_dist, cand_pos, cand_frame, interval, primary, contour, count,
         origin, plane, direction, margin, *, includemargin=0.):
    """Borrow the native cap manifold inputs and three disjoint resident tables; update only interval.

    interval and includemargin are static for the pair. The four clipped rows
    replace (rather than extend) the primary. With no manifold, retain just
    the valid primary, if any. Lower the fused Context with execute_ops.
    """
    start, width = map(index, interval)
    capacity = cand_dist.shape[0]
    tables = cand_dist, cand_pos, cand_frame
    if width != 4 or start < 0 or start + width > capacity:
        raise ValueError('expected a four-slot interval inside the candidate table')
    if any(table.shape != (capacity, cols) for table, cols in zip(tables, (1, 3, 9), strict=True)):
        raise ValueError('expected candidate distance, position and frame tables')

    valid, total, *fields = _native_cap_manifold.emit(cx, primary, contour, count, origin, plane, direction, margin)
    cx.release(total)
    primary_only = cx.binary('le', count, 0.)
    cx.issue('mul', primary_only, primary_only, valid.rows(0, 1))
    fills = max(CONTACT_INACTIVE_DIST, float(includemargin)), 0., 0.
    for table, field, fill in zip(tables, fields, fills, strict=True):
        target = table.rows(start, width)
        _masked_write(cx, target, field.rows(1, width), valid.rows(1, width), fill)
        for col in range(target.shape[1]):
            cx.issue('copy_if', target.rows(0, 1).cols(col), field.rows(0, 1).cols(col), primary_only)
        cx.release(field)
    for tile in (primary_only, valid):
        cx.release(tile)
