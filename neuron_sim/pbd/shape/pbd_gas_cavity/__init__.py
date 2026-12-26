"""Fixed-mass ideal gas cavities coupled to a compliant triangular boundary."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_gas_cavity",
    summary="One resident XPBD step for closed, fixed-mass gas cavities.",
    reference=("GasCavityStep", "pbd_gas_cavity"),
    kernel=("build", "GasCavityStep", "Model", "BINDING", "emit", "prepare", "unpack", "pbd_gas_cavity"),
    static=(),
    host=(),
    device_entry="pbd_gas_cavity",
    status="simulator",
    internal=False,
)
