"""C-compatible implicitfast integration, including standalone free-body blocks."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="integrate_implicit",
    summary="Implicitfast integration with actuator and damping derivatives and standalone free-body solves.",
    reference=("deriv_smooth_vel", "run"),
    kernel=("build", "emit_lu6", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING", "implicit_muscles", "implicit_tables", "check_supported"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
