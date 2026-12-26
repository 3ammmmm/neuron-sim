"""Frame impulse cache and first-substep TGS velocity initialization."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_frame_warmstart",
    summary="Frame impulse cache that seeds first-substep TGS velocities from the previous frame.",
    reference=("FrameHistory", "WarmStart", "save_frame_history", "tgs_frame_warmstart"),
    kernel=("build", "FrameHistory", "WarmStart", "SAVE", "BINDING", "emit_save", "emit", "save_frame_history",
            "tgs_frame_warmstart"),
    static=(),
    host=(),
    device_entry="tgs_frame_warmstart",
    status="simulator",
    internal=False,
    entries=(("save_frame_history", "save_frame_history", "Replace the frame cache with filtered full-frame totals."),),
)
