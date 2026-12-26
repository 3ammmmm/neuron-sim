"""Work-balanced sub-batches for hard distance and area projections."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_color_balance",
    summary="Resident, work-balanced hard PBD sweeps with original-slot history.",
    reference=("ColorPlan", "BalancedStep", "pbd_color_balance"),
    kernel=("build", "BINDING", "ColorPlan", "BalancedStep", "Model", "bind", "unpack", "pbd_color_balance", "emit"),
    static=(),
    host=(),
    device_entry="pbd_color_balance",
    status="simulator",
    internal=False,
)
