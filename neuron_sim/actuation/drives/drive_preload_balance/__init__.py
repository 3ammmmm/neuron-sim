"""Static preload for linear series-elastic transmissions."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_preload_balance",
    summary="Static preload balance for linear series-elastic drive transmissions.",
    reference=("PreloadState", "drive_preload_balance"),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
