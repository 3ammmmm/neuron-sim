"""Counter-based environment random streams using Philox4x32-10."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="env_random_stream",
    summary="Counter-based environment samples using Philox4x32-10, with runtime keys and per-row commit.",
    reference=("env_random_stream",),
    kernel=("build", "BINDING", "bind", "unpack", "emit", "execute_ops", "env_random_stream"),
    static=(),
    host=(),
    device_entry="env_random_stream",
    status="chip",
    internal=False,
)
