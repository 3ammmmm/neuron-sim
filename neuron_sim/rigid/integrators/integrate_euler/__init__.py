"""Semi-implicit Euler integration with implicit diagonal DoF damping."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="integrate_euler",
    summary="Semi-implicit Euler step of position, velocity, activation and time with implicit DoF damping.",
    reference=("advance", "run"),
    kernel=("build", "EulerContext", "execute_blocks", "emit_advance", "emit", "sbuf_bytes"),
    static=("BINDING", "integration_tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
