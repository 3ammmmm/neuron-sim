"""Torque-limited clutch rows on shared shaft velocities."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_clutch",
    summary="Fixed-order torque-limited clutch sweeps on shared shaft velocities.",
    reference=("ClutchResult", "pgs_clutch"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
