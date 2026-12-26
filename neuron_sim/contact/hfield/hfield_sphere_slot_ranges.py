"""Static candidate slots for sphere–height-field pairs."""

from operator import index

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="hfield_sphere_slot_ranges",
    summary="Static candidate slot ranges for sphere and height-field pairs.",
    reference=(),
    kernel=(),
    static=("hfield_sphere_slot_ranges",),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def hfield_sphere_slot_ranges(hfields, pair_hfield_ids, start_slot=0):
    """Return (tuple of ranges in pair order, next free slot).

    Pass make_convex(model).hfields and one hfield asset ID per pair.
    Within each range the slot offset is the row-major C prism ID,
    with triangle 0 immediately before triangle 1 in each cell.
    """
    next_slot = index(start_slot)
    if next_slot < 0:
        raise ValueError('start_slot must be nonnegative')
    ranges = []
    for asset in pair_hfield_ids:
        if asset < 0:
            raise IndexError('negative hfield asset ID')
        rows, cols = hfields[asset].hfield_data.shape
        stop = next_slot + 2 * (rows - 1) * (cols - 1)
        ranges.append(range(next_slot, stop))
        next_slot = stop
    return tuple(ranges), next_slot
