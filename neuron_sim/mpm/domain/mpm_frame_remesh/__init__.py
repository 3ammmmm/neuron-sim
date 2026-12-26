"""World-space coarsening and refinement between prescribed moving grids."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_frame_remesh",
    summary="Transactional world-space particle merge and split between moving grids, then a zero-step transfer.",
    reference=("Result", "run"),
    kernel=("build", "Result", "Transfer", "KINEMATIC", "INPUTS", "INTEGER", "Spec", "emit", "prepare", "execute",
            "run"),
    static=("BINDING",),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
