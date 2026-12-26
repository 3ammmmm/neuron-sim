"""Explicit heat exchange between embedded tetrahedral points and PBD anchors."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_pbd_heat",
    summary="Explicit heat exchange between embedded FEM points and PBD anchors.",
    reference=("FemPbdHeat", "fem_pbd_heat"),
    kernel=("build", "FemPbdHeat", "BINDING", "emit", "prepare", "fem_pbd_heat"),
    static=(),
    host=(),
    device_entry="fem_pbd_heat",
    status="simulator",
    internal=False,
)
