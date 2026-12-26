"""Pinhole and fisheye camera lenses: world points to pixels and pixels to world-space unit rays."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="camera_lens",
    summary="Pinhole and fisheye camera lenses: world points to pixels and pixels to world-space unit rays.",
    reference=("project", "rays"),
    kernel=("build", "emit", "rays", "project"),
    static=("STAGES", "BINDING", "PROJECT", "Lens", "Camera", "Query"),
    host=("cameras", "bind", "ray_inputs", "trace"),
    device_entry="rays",
    status="chip",
    internal=False,
    reference_entry="rays",
    entries=(("project", "project", "Project world points to pixel coordinates with per-sample validity."),),
)
