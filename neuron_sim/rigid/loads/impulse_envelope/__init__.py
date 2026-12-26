"""Finite-duration world impulses applied at moving body-local points."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="impulse_envelope",
    summary="Step-average world loads from piecewise-linear impulse schedules at moving body-local points.",
    reference=("ImpulseHistory", "ImpulseResult", "impulse_envelope"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
