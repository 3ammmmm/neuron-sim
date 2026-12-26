"""Stable first-fit contact batches with shared rigid-body velocities."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_color_sweep",
    summary="First-fit contact coloring and fixed-round two-body projected Gauss-Seidel on shared velocities.",
    reference=("ColorSweep", "pgs_color_sweep"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
