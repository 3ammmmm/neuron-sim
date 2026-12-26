"""One-way, torque-limited couplings between independent rotors and loads."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="overrunning_drive",
    summary="Couple rotor and load pairs through a one-way, torque-limited overrunning clutch.",
    reference=("OverrunningResult", "step"),
    kernel=("build", "BINDING", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
    reference_entry="step",
)
