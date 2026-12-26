"""World positions and velocities of points rigidly attached to bodies, sampled from one motion snapshot."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="coupling_point_motion",
    summary="World positions and velocities of points rigidly attached to bodies, sampled from one motion snapshot.",
    reference=("Motion", "run"),
    kernel=("build", "Motion", "emit", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
