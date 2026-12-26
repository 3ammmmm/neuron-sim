"""Reversible heat exchange and small-strain feedback on linear tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_thermoelastic_work",
    summary="Reversible thermoelastic heating from volumetric strain rate with thermal stress feedback.",
    reference=("FemThermoelasticWork", "fem_thermoelastic_work"),
    kernel=("build", "BINDING", "FemThermoelasticWork", "emit", "WorkKernel", "fem_thermoelastic_work"),
    static=(),
    host=(),
    device_entry="fem_thermoelastic_work",
    status="simulator",
    internal=False,
)
