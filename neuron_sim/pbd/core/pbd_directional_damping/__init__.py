"""Velocity damping along projected PBD edges."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_directional_damping",
    summary="Synchronous rounds of velocity damping along projected PBD edges, with support impulses and energy lost.",
    reference=("DirectionalDamping", "pbd_directional_damping"),
    kernel=("build", "BINDING", "DirectionalDamping", "emit", "pbd_directional_damping"),
    static=(),
    host=(),
    device_entry="pbd_directional_damping",
    status="simulator",
    internal=False,
)
