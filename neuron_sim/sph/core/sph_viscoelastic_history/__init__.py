"""Lagrangian SPH polymer history with frozen-gradient transport and stress feedback."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_viscoelastic_history",
    summary="Upper-convected SPH polymer conformation with exact relaxation and stress feedback on velocity.",
    reference=("sph_viscoelastic_history",),
    kernel=("build", "BINDING", "emit", "run_frame", "sph_viscoelastic_history"),
    static=(),
    host=(),
    device_entry="sph_viscoelastic_history",
    status="simulator",
    internal=False,
)
