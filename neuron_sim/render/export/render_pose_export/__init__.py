"""Publish retained world poses of selected scene objects from independently versioned fields."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_pose_export",
    summary="Publish retained world poses of selected scene objects from independently versioned fields.",
    reference=("RenderPoseFrame", "run", "RenderPosePublisher"),
    kernel=("build", "emit", "PoseKernel"),
    static=("STAGES", "SOURCES", "SceneObject", "scene_objects", "RenderPoseState", "STATE", "BINDING",
            "RenderPoseExchange", "RenderPoseResult", "initial_state", "source_groups", "make_exchange"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
