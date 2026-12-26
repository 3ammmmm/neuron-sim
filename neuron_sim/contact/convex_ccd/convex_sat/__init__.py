"""Separating-axis queries on convex hulls expressed in a common frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="convex_sat",
    summary="Separating-axis queries on convex hulls expressed in a common frame.",
    reference=("sat_box_box", "sat_gaussmap"),
    kernel=("emit_sat_box_box", "emit_sat_gaussmap"),
    static=("EDGE_NORM2_MIN", "INVALID_OVERLAP", "FACE_COS_LIMIT"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
