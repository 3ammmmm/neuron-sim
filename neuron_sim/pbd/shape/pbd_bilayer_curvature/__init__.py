"""Thermal bilayer bending of triangle hinges with compliant dihedral projection."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_bilayer_curvature",
    summary="Thermal bilayer curvature targets with simultaneous compliant hinge projection.",
    reference=("BilayerStep", "pbd_bilayer_curvature"),
    kernel=("build", "BilayerStep", "BINDING", "emit", "pbd_bilayer_curvature"),
    static=(),
    host=(),
    device_entry="pbd_bilayer_curvature",
    status="simulator",
    internal=False,
)
