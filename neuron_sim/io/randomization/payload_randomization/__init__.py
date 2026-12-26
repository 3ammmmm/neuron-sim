"""Compose mounted payloads from immutable body parameters."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="payload_randomization",
    summary="Compose mounted payload mass, center of mass and inertia into immutable body parameters per environment.",
    reference=("payload_randomization",),
    kernel=("build", "FIELDS", "SLOTS", "BINDING", "TOL", "emit", "PayloadKernel", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
