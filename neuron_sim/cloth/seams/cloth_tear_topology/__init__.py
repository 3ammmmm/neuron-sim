"""Irreversible cuts in oriented triangle cloth."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_tear_topology",
    summary="Irreversible cuts in oriented triangle cloth that split vertex fans and release seams per environment.",
    reference=("ClothTopology", "initialize", "cloth_tear_topology"),
    kernel=("build", "BINDING", "Layout", "bind", "emit", "cloth_tear_topology"),
    static=(),
    host=(),
    device_entry="cloth_tear_topology",
    status="chip",
    internal=False,
)
