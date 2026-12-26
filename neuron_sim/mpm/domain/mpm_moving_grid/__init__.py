"""Quadratic affine transfer in prescribed moving Cartesian frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_moving_grid",
    summary="Quadratic APIC transfer on a grid that moves with a prescribed rigid frame.",
    reference=("Frame", "Transfer", "run"),
    kernel=("build", "BINDING", "Grid", "pack_frame", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
