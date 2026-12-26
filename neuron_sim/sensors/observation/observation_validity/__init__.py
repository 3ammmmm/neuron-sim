"""Observations composed from timestamped, independently arriving channels with hold, default and expiry rules."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="observation_validity",
    summary="Commit one frame of timestamped channels and report each channel's value, age, source and validity.",
    reference=("SAMPLE", "HELD", "DEFAULT", "INVALID", "NEVER", "EXPIRED", "SampleHistory", "ValidityResult",
               "observation_validity"),
    kernel=("build", "BINDING", "SampleHistory", "ValidityResult", "emit", "observation_validity"),
    static=(),
    host=(),
    device_entry="observation_validity",
    status="simulator",
    internal=False,
)
