"""Two-phase SPH interface normals and symmetric interface repulsion."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_multiphase",
    summary="Reconstruct binary SPH interface normals and apply symmetric repulsion between unlike phases.",
    reference=("sph_multiphase",),
    kernel=("build", "BINDING", "emit", "bind", "sph_multiphase"),
    static=(),
    host=(),
    device_entry="sph_multiphase",
    status="simulator",
    internal=False,
)
