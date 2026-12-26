"""Local electrothermal drive windings with a lumped thermal state and a shared supply bus."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_electrothermal",
    summary="One step of drive windings with thermal derating, lumped heating and a shared drooping supply bus.",
    reference=("ElectrothermalResult", "run"),
    kernel=("build", "BINDING", "Frame", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
)
