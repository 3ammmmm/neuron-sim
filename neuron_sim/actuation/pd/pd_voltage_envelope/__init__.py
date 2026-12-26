"""Voltage-limited implicit PD for coupled, directly driven axes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_voltage_envelope",
    summary="Coupled implicit PD whose force bounds follow a motor winding's voltage and current limits.",
    reference=("VoltagePDResult", "step"),
    kernel=("build", "BINDING", "VoltagePDResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
