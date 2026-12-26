"""Body spatial velocities and the time derivatives of the motion axes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="com_vel",
    summary="Top-down body spatial velocities and time derivatives of the motion axes.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("BINDING", "velocity_groups"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
