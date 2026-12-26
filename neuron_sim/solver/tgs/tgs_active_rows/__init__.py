"""Fixed-order unilateral TGS sweeps over supplied contact rows and rigid bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_active_rows",
    summary="Fixed-order unilateral TGS sweeps over supplied normal contact rows.",
    reference=("ActiveRowsTrace", "tgs_active_rows"),
    kernel=("build", "BINDING", "ActiveRowsTrace", "emit", "unpack", "tgs_active_rows"),
    static=(),
    host=(),
    device_entry="tgs_active_rows",
    status="simulator",
    internal=False,
)
