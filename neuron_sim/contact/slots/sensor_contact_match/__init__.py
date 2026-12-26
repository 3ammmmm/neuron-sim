"""Geometry-only membership of contact slots in contact sensor declarations."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_contact_match",
    summary="Mark the valid contact slots whose geometry pair matches each contact sensor declaration.",
    reference=("match",),
    kernel=("execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
    pattern="emitter",
)
