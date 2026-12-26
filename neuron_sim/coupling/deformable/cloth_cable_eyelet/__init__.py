"""Sliding material contacts on one ordered cable threaded through cloth."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_cable_eyelet",
    summary="Sliding material contacts on one ordered cable threaded through cloth.",
    reference=("EyeletSide", "ClothCableEyelet", "cloth_cable_eyelet"),
    kernel=("build", "EyeletSide", "ClothCableEyelet", "BINDING", "emit", "prepare", "result",
            "cloth_cable_eyelet"),
    static=(),
    host=(),
    device_entry="cloth_cable_eyelet",
    status="simulator",
    internal=False,
)
