"""Regenerative and friction braking on shared rigid shafts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_brake_blend",
    summary="Regenerative and friction braking on shared shafts with one electrical store per environment.",
    reference=("BlendResult", "run"),
    kernel=("build", "BINDING", "BlendResult", "emit", "bind", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
