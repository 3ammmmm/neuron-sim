"""Partition-driven SPH component transfer across material interfaces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_phase_transfer",
    summary="Conservative partition-driven component transfer between SPH particles of different materials.",
    reference=("run",),
    kernel=("build", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
