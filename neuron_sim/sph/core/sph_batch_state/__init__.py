"""Fused SPH restore and advance on a fixed-slot batch Data layout."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_batch_state",
    summary="Fused SPH restore and advance on a fixed-slot batch Data layout.",
    reference=("MATERIAL", "STATE", "BINDING", "FIELDS", "BatchLayout"),
    kernel=("build", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
