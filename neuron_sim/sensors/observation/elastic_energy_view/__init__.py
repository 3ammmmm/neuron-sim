"""Spring energy and damper losses of scalar joints and tendons."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="elastic_energy_view",
    summary="Compute linear spring energy, restoring force and damper dissipation per joint and tendon element.",
    reference=("ElasticEnergyView", "elastic_energy_view"),
    kernel=("build", "ElasticEnergyView", "BINDING", "emit", "prepare", "unpack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
