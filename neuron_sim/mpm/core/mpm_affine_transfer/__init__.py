"""Trilinear affine MPM transfer on flat exchange arrays with a supplied stencil."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_affine_transfer",
    summary="Trilinear affine MPM particle-to-grid and grid-to-particle transfer on flat exchange arrays.",
    reference=("particle_to_grid", "grid_to_particle"),
    kernel=("build", "BINDING", "RECONSTRUCT", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    reference_entry="particle_to_grid",
)
