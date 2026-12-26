"""Candidate-only cylinder-cylinder pairs for standalone and fused contact assembly."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_cylinder_cylinder",
    summary="Candidate-only cylinder-cylinder pairs for standalone and fused contact assembly.",
    reference=("run",),
    kernel=("build", "emit", "execute_ops", "sbuf_bytes"),
    static=("BINDING",),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
