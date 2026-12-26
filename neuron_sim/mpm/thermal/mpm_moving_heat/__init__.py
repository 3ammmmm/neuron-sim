"""Moving volumetric heat sources deposited on a frozen MPM particle configuration."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_moving_heat",
    summary="Moving volumetric heat sources deposited at four midpoints with one enthalpy inversion.",
    reference=("MovingHeat", "run"),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
