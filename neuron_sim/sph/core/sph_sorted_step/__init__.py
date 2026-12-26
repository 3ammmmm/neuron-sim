"""Cell-sorted SPH step for one scene too large for the all-pairs step: the data contract (cell keys, the stable
sort, cell ranges, padded neighbour lists, boundary particles) and its vectorised reference model."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_sorted_step",
    summary="Data contract and reference model of the cell-sorted SPH step: cell keys, padded neighbour lists, "
            "boundary particles and a fixed summation order.",
    reference=("Cache", "active", "build", "rebuild_mask", "fold", "density_terms", "forces", "evaluate", "run"),
    kernel=(),
    static=("SORTED_KEY_LIMIT", "SortedDimensions", "SORTED_STATE", "SORTED_CACHE", "SORTED_INPUT", "SORTED_OUTPUT",
            "SORTED_PAIR_OUTPUTS", "sorted_fields", "check_sorted_layout", "BLOCK", "NONE", "REACH", "SLACK",
            "CELL_MARGIN", "cell_rounding", "list_radius_limit", "neighbor_width", "plan", "cells", "keys", "sort",
            "starts", "ranges", "merge", "pad", "slot_lists"),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)
