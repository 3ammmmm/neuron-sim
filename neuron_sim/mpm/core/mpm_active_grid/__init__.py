"""Frame-local sparse MPM node addresses and force-free PIC transfer."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_active_grid",
    summary="Stable, frame-local MPM compaction and PIC transfer on resident tiles.",
    reference=("ActiveGrid", "run"),
    kernel=("build", "ActiveGrid", "BINDING", "execute_ops", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
