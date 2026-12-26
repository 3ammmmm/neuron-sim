"""Generalized Maxwell transmission branches driven by prescribed endpoint motion."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_visco_link",
    summary="Advance generalized Maxwell branches between two prescribed endpoints for one timestep.",
    reference=("ViscoLinkResult", "step"),
    kernel=("build", "ViscoLinkResult", "BINDING", "emit", "step"),
    static=(),
    host=(),
    device_entry="step",
    reference_entry="step",
    status="simulator",
    internal=False,
)
