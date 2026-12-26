"""Time-filtered texture layers shared by a batch of environments."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="texture_sequence",
    summary="Selects animation frames at runtime and filters seven texture channels jointly.",
    reference=("SequenceSample", "sample_texture_sequence"),
    kernel=("build", "SequenceSample", "BINDING", "TextureSpec", "bind", "emit", "sample_texture_sequence"),
    static=(),
    host=(),
    device_entry="sample_texture_sequence",
    status="simulator",
    internal=False,
    reference_entry="sample_texture_sequence",
)
