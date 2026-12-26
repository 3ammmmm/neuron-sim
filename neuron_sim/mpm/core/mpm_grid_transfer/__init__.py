"""Bidirectional, conservative transfer on aligned 2:1 MPM levels."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_grid_transfer",
    summary="Conservative PIC transfer between aligned 2:1 MPM node grids, in either direction.",
    reference=("GridTransfer", "run"),
    kernel=("build", "BINDING", "GridTransfer", "TransferData", "MASKS", "Model", "emit", "prepare", "unpack",
            "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
