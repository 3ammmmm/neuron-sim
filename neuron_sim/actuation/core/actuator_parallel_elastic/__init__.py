"""Implicit load step for torque drives in parallel with unilateral springs."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="actuator_parallel_elastic",
    summary="One implicit load step of force-limited drives acting in parallel with unilateral springs.",
    reference=("ParallelElasticResult", "step"),
    kernel=("build", "BINDING", "ParallelElasticResult", "emit", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
