"""Fourth-order Runge-Kutta integration on the joint configuration manifold."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="integrate_rk4",
    summary="Fourth-order Runge-Kutta step from an evaluated forward state on the joint configuration manifold.",
    reference=("run",),
    kernel=("build", "build_resident", "sbuf_bytes"),
    static=("BINDING", "stage_model", "advance_tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
