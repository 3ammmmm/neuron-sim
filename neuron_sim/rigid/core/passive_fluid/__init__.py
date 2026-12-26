"""Body-level viscosity and drag using the C inertia-box convention."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="passive_fluid",
    summary="Inertia-box fluid viscosity and drag loads projected into generalized coordinates.",
    reference=("run",),
    kernel=("build", "coefficients", "emit", "sbuf_bytes"),
    static=("BINDING", "inertia_boxes"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
