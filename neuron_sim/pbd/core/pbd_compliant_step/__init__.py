"""Sequential compliant distance projection steps for batched particles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_compliant_step",
    summary="Substepped PBD steps with ordered compliant distance projections and accumulated multipliers.",
    reference=("CompliantStep", "pbd_compliant_step"),
    kernel=("build", "BINDING", "CompliantStep", "emit", "pbd_compliant_step"),
    static=(),
    host=(),
    device_entry="pbd_compliant_step",
    status="simulator",
    internal=False,
)
