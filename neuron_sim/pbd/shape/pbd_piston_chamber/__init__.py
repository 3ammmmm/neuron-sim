"""Sealed ideal gas between a deformable closed shell and a separate piston."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_piston_chamber",
    summary="Prescribed shell and piston endpoints with runtime chamber membership and gas work.",
    reference=("PistonChamberStep", "pbd_piston_chamber"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
