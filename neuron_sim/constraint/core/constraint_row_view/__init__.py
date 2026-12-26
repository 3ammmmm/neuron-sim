"""Stable source-wise constraint records and untruncated J-transpose forces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="constraint_row_view",
    summary="Stable source-wise constraint records and untruncated J-transpose forces.",
    reference=("ConstraintRowView", "constraint_row_view"),
    kernel=("build", "ConstraintRowView", "BINDING", "RowKernel", "emit", "constraint_row_view"),
    static=(),
    host=(),
    device_entry="constraint_row_view",
    status="simulator",
    internal=False,
)
