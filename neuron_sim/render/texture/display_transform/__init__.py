"""Batched linear-light to display conversion."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="display_transform",
    summary="Runtime camera exposure, Reinhard mapping and sRGB image output.",
    reference=("DisplayTransform", "display_transform"),
    kernel=("build", "BINDING", "DisplaySpec", "DisplayTransform", "bind", "emit", "execute_ops",
            "display_transform"),
    static=(),
    host=(),
    device_entry="display_transform",
    status="simulator",
    internal=False,
)
