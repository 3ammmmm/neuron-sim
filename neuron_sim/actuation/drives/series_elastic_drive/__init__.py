"""Backward Euler for independent series-elastic rotor/load pairs."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="series_elastic_drive",
    summary="Implicit series-elastic rotor and load step with limited motor torque and per-environment commits.",
    reference=("SeriesElasticResult", "step"),
    kernel=("build", "SeriesElasticResult", "BINDING", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
