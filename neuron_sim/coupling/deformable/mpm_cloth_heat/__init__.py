"""Cloth heat exchange with a quadratic MPM grid or directly with particle enthalpy."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_cloth_heat",
    summary="Ordered grid transfer and simultaneous particle and triangle enthalpy exchange with cloth.",
    reference=("ClothHeat", "mpm_cloth_heat", "EnthalpyExchange", "run"),
    kernel=("build", "GRID_BINDING", "ClothHeat", "HeatData", "Model", "emit", "execute_ops", "prepare", "run",
            "EnthalpyExchange", "ExchangeData", "EnthalpyModel", "emit_enthalpy", "prepare_enthalpy"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
    entries=(("mpm_cloth_heat", "run", "Ordered quadratic grid transfer with one exchange per cloth triangle."),),
)
