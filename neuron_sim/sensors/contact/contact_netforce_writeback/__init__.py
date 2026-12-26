"""Write force-only net CONTACT declarations from this frame's constraint rows."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_netforce_writeback",
    summary="Write the world-frame net contact force of each force-only netforce sensor into the sensor data.",
    reference=("run",),
    kernel=("build", "BINDING", "emit", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
