"""Grouped Thevenin power sources with an RC polarization branch."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_source_polarization",
    summary="Shared Thevenin sources with RC polarization state feeding grouped drive power requests.",
    reference=("SourcePolarizationResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
