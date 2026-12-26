"""Fixed and spatial tendon lengths, Jacobians and wrap path records."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tendon",
    summary="Fixed and spatial tendon lengths, Jacobians and wrap path records.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("STAGES", "MECHANICS_WRITES", "PATH_WRITES", "KERNEL_WRITES", "BINDING", "path_slots", "indices",
            "geom_indices", "ChainGraph", "chain_indices", "spool_indices", "check_supported", "site_dof_mask"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
