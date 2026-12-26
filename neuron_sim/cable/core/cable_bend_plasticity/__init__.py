"""Rate-independent bending plasticity for directed cable chains."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_bend_plasticity",
    summary="Radial return of hinge bending moments with plastic curvature, history and node loads.",
    reference=("CableBendPlasticity", "run"),
    kernel=("build", "CableBendPlasticity", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
