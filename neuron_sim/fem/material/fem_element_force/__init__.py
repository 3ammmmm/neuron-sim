"""Local internal forces of linear tetrahedra from first Piola stress, before nodal assembly."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_element_force",
    summary="Local internal forces of linear tetrahedra from first Piola stress, before nodal assembly.",
    reference=("fem_element_force",),
    kernel=("build", "BINDING", "emit", "ForceKernel", "fem_element_force"),
    static=(),
    host=(),
    device_entry="fem_element_force",
    status="chip",
    internal=False,
)
