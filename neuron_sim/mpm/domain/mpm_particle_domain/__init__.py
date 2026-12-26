"""Finite-box MPM transfer with dense transfers and stable device compaction."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_particle_domain",
    summary="Finite particle boxes with cell integration, dense transfers and stable compaction.",
    reference=("Transfer", "run"),
    kernel=("build", "Transfer", "BINDING", "emit", "execute_ops", "unpack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
