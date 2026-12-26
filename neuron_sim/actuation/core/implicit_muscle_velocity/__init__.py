"""Velocity derivative of muscle actuator forces for the implicitfast integrator."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="implicit_muscle_velocity",
    summary="Muscle force slopes with respect to velocity and their dense joint-space derivative matrix.",
    reference=("muscle_gain_vel", "run"),
    kernel=("build", "BINDING", "emit", "MuscleKernel", "sbuf_bytes"),
    static=("READS", "muscle_tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
