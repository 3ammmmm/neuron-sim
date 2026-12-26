"""One common force evaluation and semi-implicit step for FEM, cloth and cable grids."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_cloth_cable",
    summary="One common force evaluation and semi-implicit step for FEM, cloth and cable grids.",
    reference=("Mesh", "Binding", "Joint", "Segments", "Point", "Connection", "Nodes", "Step", "fem_cloth_cable"),
    kernel=("build", "Point", "Connection", "Nodes", "Step", "BINDING", "prepare", "emit", "unpack",
            "fem_cloth_cable"),
    static=(),
    host=(),
    device_entry="fem_cloth_cable",
    status="simulator",
    internal=False,
)
