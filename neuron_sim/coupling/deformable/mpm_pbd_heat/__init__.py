"""Heat exchange between MPM particles and PBD points through a shared grid or direct attachments."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_pbd_heat",
    summary="Conservative heat exchange between MPM particles and PBD points via a grid or attachments.",
    reference=("AttachmentHeat", "run_attached", "HeatExchange", "run"),
    kernel=("build", "GRID_BINDING", "HeatExchange", "HeatData", "MASKS", "Model", "emit", "prepare", "run",
            "AttachmentHeat", "AttachmentData", "ATTACHED_MASKS", "AttachmentModel", "emit_attached", "build_attached",
            "prepare_attached", "run_attached"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
    entries=(("run_attached", "run_attached", "Direct attachment exchange followed by one ordered XPBD sweep."),),
)
