"""One signed volume constraint with moving mean-vertex caps."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_open_chamber",
    summary="Resident XPBD projection with runtime face and boundary incidence.",
    reference=("OpenChamberStep", "pbd_open_chamber"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
