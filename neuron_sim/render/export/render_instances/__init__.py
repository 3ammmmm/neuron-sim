"""External instance frames from current body poses and a static instance table."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_instances",
    summary="External instance frames from current body poses and a static instance table.",
    reference=("RenderInstances", "run"),
    kernel=("build", "BINDING", "RenderInstances", "InstanceKernel", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
