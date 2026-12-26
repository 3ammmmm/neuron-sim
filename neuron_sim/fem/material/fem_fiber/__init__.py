"""Tension-only fiber reinforcement for linear tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_fiber",
    summary="Tension-only fiber reinforcement for linear tetrahedra.",
    reference=("FemFiber", "fem_fiber"),
    kernel=("build", "BINDING", "FemFiber", "emit", "FiberKernel", "fem_fiber"),
    static=(),
    host=(),
    device_entry="fem_fiber",
    status="simulator",
    internal=False,
)
