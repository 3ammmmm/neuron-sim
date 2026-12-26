"""Fixed-budget TGS length limits on shared generalized velocities."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_transmission_limit",
    summary="Fixed-budget TGS actuator length limits applied to shared generalized velocities per substep.",
    reference=("TransmissionLimitTrace", "tgs_transmission_limit"),
    kernel=("build", "BINDING", "TransmissionLimitTrace", "emit", "tgs_transmission_limit"),
    static=(),
    host=(),
    device_entry="tgs_transmission_limit",
    status="simulator",
    internal=False,
)
