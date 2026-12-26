"""Local affine velocity reconstruction on incomplete MPM stencils."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_gradient_fit",
    summary="Weighted local affine velocity fit on incomplete MPM stencils, advancing the deformation gradient.",
    reference=("Fit", "mpm_gradient_fit"),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
