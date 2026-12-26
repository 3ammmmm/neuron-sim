"""One predicted particle substep with permanent plastic distance deformation."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_distance_plastic",
    summary="Plastic flow of distance rest lengths followed by ordered XPBD distance projections.",
    reference=("PlasticStep", "pbd_distance_plastic"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
