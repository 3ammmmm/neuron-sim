"""Matrix-engine gather and scatter between item sets of one environment that lie across partitions."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="exchange_ops",
    summary="Gather and scatter across partitions on the matrix engine: one-hot matmuls with PSUM accumulation.",
    reference=("onehot", "gather", "scatter", "clean", "partition_or"),
    kernel=("OPS", "TRANSPOSE_OPS", "PSUM_BANK_FLOATS", "IDENTITY_BYTES", "check_index_ports", "emit_onehot",
            "emit_gather", "emit_scatter", "emit_clean", "emit_partition_or", "sbuf_bound", "block_mask",
            "execute_ops"),
    static=("BLOCK", "PSUM_BANK_FLOATS", "NONE", "check_partitions", "rows_for", "env_base", "slots", "pack",
            "unpack", "index_table", "gather_schedule", "scatter_schedule", "dense_schedule", "check_schedule"),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)
