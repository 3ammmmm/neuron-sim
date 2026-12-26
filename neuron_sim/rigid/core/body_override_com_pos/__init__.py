"""Centre-of-mass quantities computed from per-environment body mass overrides."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="body_override_com_pos",
    summary="Centres of mass, spatial inertias and motion axes from per-environment body records.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes", "run_segment"),
    static=("OVERRIDES", "BINDING", "diagonal_bodies", "check_records", "body_records", "records",
            "record_consumers", "needs_host_records"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
