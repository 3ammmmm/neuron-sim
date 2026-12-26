"""Elastic PIC step with one environment spread over several SBUF partitions, bricks in a runtime loop."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_wide_step",
    summary="Elastic PIC step over P partitions per environment: bricks in a runtime loop, matrix-engine exchange.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=("PARTITIONS", "ROWS", "DRIFT", "REBUCKET", "DEFAULT_DRIFT", "MOVED", "Bricks", "bricks", "partitions",
            "of", "rebucketed", "node_slots", "local", "stray", "wide_fields"),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
    pattern="segment",
)
