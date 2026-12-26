"""Elastic PIC step with one environment spread over several SBUF partitions and its particles streamed from HBM."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_stream_step",
    summary="Wide elastic PIC step with the particles in HBM: blocks of particle rows in runtime loops, grid in SBUF.",
    reference=("run",),
    kernel=("build", "BINDING", "emit"),
    static=("ROWS", "BUFFERS", "DEFAULT_ROWS", "DEFAULT_BUFFERS", "Stream", "stream", "streamed", "of", "Blocks",
            "as_bricks", "exchange_counts", "check"),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
    pattern="segment",
)
