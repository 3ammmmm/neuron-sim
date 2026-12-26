"""Point-light irradiance from tabulated angular intensities."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="light_profile",
    summary="Point-light irradiance from tabulated angular intensity profiles.",
    reference=("ProfileShading", "shade"),
    kernel=("build", "BINDING", "ProfileShading", "ProfileSpec", "bind", "emit", "shade"),
    static=(),
    host=(),
    device_entry="shade",
    status="simulator",
    internal=False,
    reference_entry="shade",
)
