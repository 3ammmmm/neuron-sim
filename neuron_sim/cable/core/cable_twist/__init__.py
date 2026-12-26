"""Material frames and torsional dynamics of directed cable chains."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_twist",
    summary="Material frames, hinge twist, torsional torques and axial spin update on directed cables.",
    reference=("CableTwist", "run"),
    kernel=("build", "CableTwist", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
