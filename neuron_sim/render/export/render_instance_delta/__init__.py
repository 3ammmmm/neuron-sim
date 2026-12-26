"""Stable commits for external render views. History also carries the target key order."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_instance_delta",
    summary="Stable per-view commits of removed, added, moved and rebound render instances.",
    reference=("InstanceFrame", "InstanceRecords", "RenderInstanceDelta", "render_instance_delta"),
    kernel=("build", "BINDING", "InstanceRecords", "RenderInstanceDelta", "bind", "run", "emit"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
