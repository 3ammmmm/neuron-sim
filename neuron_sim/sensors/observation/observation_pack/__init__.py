"""Routing of named observation components between batch fields and dense frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="observation_pack",
    summary="Pack routed field components into dense observation frames with validity bits.",
    reference=("Route", "observation_pack", "observation_unpack"),
    kernel=("build", "BINDING", "UNPACK", "emit", "emit_unpack", "observation_pack", "observation_unpack"),
    static=(),
    host=(),
    device_entry="observation_pack",
    status="simulator",
    internal=False,
    entries=(("observation_unpack", "observation_unpack",
              "Restore valid frame slots into independent copies of the routed fields."),),
)
