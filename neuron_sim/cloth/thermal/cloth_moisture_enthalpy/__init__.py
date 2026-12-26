"""Capillary moisture transport carrying sensible enthalpy on a cloth edge network."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_moisture_enthalpy",
    summary="One capillary water transport step on cloth edges that carries the donor's sensible heat.",
    reference=("ClothMoistureEnthalpy", "cloth_moisture_enthalpy"),
    kernel=("build", "BINDING", "ClothMoistureEnthalpy", "emit", "cloth_moisture_enthalpy"),
    static=(),
    host=(),
    device_entry="cloth_moisture_enthalpy",
    status="simulator",
    internal=False,
)
