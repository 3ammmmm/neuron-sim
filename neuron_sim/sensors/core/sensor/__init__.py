"""Shared sensor layouts, frame utilities, cutoff and writeback."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor",
    summary="Shared sensor layouts, frame and motion utilities, cutoff and packed writeback into sensordata.",
    reference=("put", "apply_cutoff", "frame", "to_ref", "object_velocity", "object_acceleration", "run_family",
               "run"),
    kernel=("build", "emit_put", "emit_cutoff", "emit_frame", "emit_to_ref", "emit_object_velocity",
            "emit_object_acceleration"),
    static=("BINDING", "FAMILIES", "SensorTable", "table", "frame_groups"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
