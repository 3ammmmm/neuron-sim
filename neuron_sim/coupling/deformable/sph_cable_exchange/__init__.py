"""Two-way SPH drag on dynamic cable segments with static connectivity."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_cable_exchange",
    summary="Exchange velocity-only SPH drag between fluid particles and cable segments sampled once per edge.",
    reference=("CableExchange", "sph_cable_exchange"),
    kernel=("build", "CableExchange", "BINDING", "emit", "prepare", "sph_cable_exchange", "run"),
    static=(),
    host=(),
    device_entry="sph_cable_exchange",
    status="simulator",
    internal=False,
)
