"""Coupled axial and torsional response of directed cable segments."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_extension_twist",
    summary="Coupled extension and twist strains, axial forces, torques and node loads of cable segments.",
    reference=("ExtensionTwist", "run"),
    kernel=("build", "ExtensionTwist", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
