"""Fused elastic PIC step with particle state as input and committed output."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_elastic_step",
    summary="Fused elastic PIC step that commits particle position, velocity and deformation gradient.",
    reference=("ParticleState", "ElasticStep", "mpm_elastic_step"),
    kernel=("build", "STATE", "PLANES", "BINDING", "StepData", "Grid", "bind", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="prepared",
    prepare="bind",
)
