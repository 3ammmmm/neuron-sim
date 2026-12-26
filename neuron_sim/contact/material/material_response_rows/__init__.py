"""Post-assembly contact response that raises normal rows to the restitution target."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="material_response_rows",
    summary="Raise contact normal rows to the mixed restitution target after soft assembly.",
    reference=("run",),
    kernel=("build", "BINDING"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
