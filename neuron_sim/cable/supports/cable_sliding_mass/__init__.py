"""Independent sliding masses on a frozen cable, with device-side arc lookup."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_sliding_mass",
    summary="Independent sliding masses on a frozen cable, with device-side arc lookup.",
    reference=("SlidingMass", "run"),
    kernel=("build", "SlidingMass", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
