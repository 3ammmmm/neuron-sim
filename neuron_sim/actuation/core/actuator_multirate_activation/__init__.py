"""Integer-clock sample and hold with independent activation intervals."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="actuator_multirate_activation",
    summary="Integer-clock sampling of drive commands with first- or second-order activation between samples.",
    reference=("State", "History", "Result", "step"),
    kernel=("build", "BINDING", "State", "History", "Result", "Spec", "bind", "step", "ActivationKernel", "emit"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
