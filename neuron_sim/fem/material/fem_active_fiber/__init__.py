"""Active strain and tension-only reinforcement in linear tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_active_fiber",
    summary="Active strain and tension-only reinforcement in linear tetrahedra.",
    reference=("FemActiveFiber", "fem_active_fiber"),
    kernel=("build", "FemActiveFiber", "BINDING", "emit", "FiberKernel", "fem_active_fiber"),
    static=(),
    host=(),
    device_entry="fem_active_fiber",
    status="simulator",
    internal=False,
)
