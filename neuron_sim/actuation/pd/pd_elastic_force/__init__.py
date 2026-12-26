"""Implicit load-force feedback for series-elastic rotors on a coupled load."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_elastic_force",
    summary="One implicit series-elastic force feedback step for geared rotors on a coupled load.",
    reference=("ElasticForceResult", "step"),
    kernel=("build", "BINDING", "ElasticForceResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
