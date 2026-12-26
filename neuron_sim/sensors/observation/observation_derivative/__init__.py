"""World linear and angular velocities from a two-slot history of timed poses."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="observation_derivative",
    summary="Estimate world velocities from timed poses with nonuniform backward differences.",
    reference=("DerivativeState", "DerivativeResult", "observation_derivative"),
    kernel=("build", "DerivativeState", "DerivativeResult", "BINDING", "emit", "pack", "unpack",
            "observation_derivative"),
    static=(),
    host=(),
    device_entry="observation_derivative",
    status="simulator",
    internal=False,
)
