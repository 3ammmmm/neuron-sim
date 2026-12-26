"""Mass-weighted PBD shape matching with simultaneous cluster projections."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_shape_matching",
    summary="Particle prediction, mass-weighted rotation fits of shared clusters and averaged simultaneous projection.",
    reference=("ShapeMatchingStep", "pbd_shape_matching"),
    kernel=("build", "ShapeMatchingStep", "BINDING", "emit", "pbd_shape_matching"),
    static=(),
    host=(),
    device_entry="pbd_shape_matching",
    status="simulator",
    internal=False,
)
