"""Rolling shutter marker observations at requested rows on an absolute two-frame timeline."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="rolling_shutter_view",
    summary="Observe body-local markers at requested rolling shutter rows, timed by exposure start and line delay.",
    reference=("RollingShutterView", "rolling_shutter_view"),
    kernel=("build", "BINDING", "RollingShutterView", "Scene", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
