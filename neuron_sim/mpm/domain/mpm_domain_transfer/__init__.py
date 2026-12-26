"""Finite-grid quadratic PIC with partition of unity on surviving nodes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_domain_transfer",
    summary="Quadratic PIC transfer on a finite grid that renormalizes weights over the surviving nodes.",
    reference=("INACTIVE", "OUTSIDE", "ZERO_WEIGHT", "TRUNCATED", "INTERIOR", "Transfer", "run"),
    kernel=("build", "BINDING", "Transfer", "ParticleData", "Grid", "emit", "execute_ops", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
