"""Sampled speed PI and a continuously stepped DC motor winding."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_speed_loop",
    summary="Sampled speed PI control driving a continuously stepped DC motor winding.",
    reference=("State", "Result", "step"),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    reference_entry="step",
)
