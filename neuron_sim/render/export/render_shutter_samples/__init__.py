"""Sample rigid instance trajectories over per-camera shutter intervals."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_shutter_samples",
    summary="Two-frame rigid pose sampling over per-camera shutter intervals for an external renderer.",
    reference=("ShutterSamples", "render_shutter_samples"),
    kernel=("build", "BINDING", "ShutterSamples", "ShutterSpec", "bind", "ShutterKernel", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
)
