"""Scheduled world wrenches at moving body-local points."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="disturbance_event",
    summary="Scheduled world wrenches at body-local points, with a count that selects the live prefix of each event row.",
    reference=("DisturbanceHistory", "disturbance_event"),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
