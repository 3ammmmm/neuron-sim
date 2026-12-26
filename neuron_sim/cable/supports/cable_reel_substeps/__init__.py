"""Resident drum sampling and ordered cable projections over a physical interval."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_reel_substeps",
    summary="Resident drum sampling and ordered cable projections over a physical interval.",
    reference=("CableReelSubsteps", "run"),
    kernel=("build", "CableReelSubsteps", "ReelSpec", "emit", "bind", "unpack", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
