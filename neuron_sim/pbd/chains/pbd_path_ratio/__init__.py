"""Compliant linear coupling of two particle polyline lengths."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_path_ratio",
    summary="Compliant projection of one polyline length minus a ratio times another toward an offset.",
    reference=("pbd_path_ratio",),
    kernel=("build", "CompliantStep", "BINDING", "emit", "pbd_path_ratio"),
    static=(),
    host=(),
    device_entry="pbd_path_ratio",
    status="simulator",
    internal=False,
)
