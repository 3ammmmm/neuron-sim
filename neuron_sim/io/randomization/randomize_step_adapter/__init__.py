"""Wrapper around the randomization step with the public signed-word port layout."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="randomize_step_adapter",
    summary="Continue the committed randomization record through ports that hold signed-word bit views.",
    reference=("run",),
    kernel=("build",),
    static=("STAGES", "BINDING", "unpack", "RandomizeConfig"),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
    pattern="segment",
)
