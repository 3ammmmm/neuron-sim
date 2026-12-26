"""Store one prism's local candidates in a resident candidate table."""

from operator import index

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST

OPERATOR = Operator(
    name="hfield_interval_store",
    summary="Store one prism's local candidates in a resident candidate table.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, cand_dist, cand_pos, cand_frame, interval, valid, dist, pos, frame):
    """Update caller-owned SBUF tables in place; all local inputs must be disjoint from them.

    interval is a static (start, width). Local row i corresponds to slot start+i;
    valid is a [P,G,width,1] float32 tile of 0/1 flags, independent of distance.
    Distance, position and row-major frame have final extents 1, 3 and 9.
    """
    start, width = map(index, interval)
    capacity = cand_dist.shape[0]
    if start < 0 or width < 0 or start + width > capacity:
        raise ValueError('interval outside candidate table')
    fields = ((cand_dist, dist, 1, CONTACT_INACTIVE_DIST), (cand_pos, pos, 3, 0), (cand_frame, frame, 9, 0))
    if valid.shape != (width, 1) or any(table.shape != (capacity, cols) or local.shape != (width, cols)
                                        for table, local, cols, _ in fields):
        raise ValueError('candidate table or local record shape mismatch')
    if width:
        for table, local, cols, fill in fields:
            target = table.rows(start, width)
            cx.issue('fill', target, target, fill)
            for col in range(cols):
                cx.issue('copy_if', target.cols(col), local.cols(col), valid)
