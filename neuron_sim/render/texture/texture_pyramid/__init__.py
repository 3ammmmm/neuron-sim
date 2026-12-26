"""Area-filtered mip chains for linear RGB atlas regions, packed finest first."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="texture_pyramid",
    summary="Builds area-filtered finest-first mip chains for static regions of a runtime RGB atlas.",
    reference=("build_texture_pyramid",),
    kernel=("build", "BINDING", "Pyramid", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
)
