"""Versioned quadratic PIC / rigid exchange on the current grid with runtime rigid identities."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_rigid_exchange",
    summary="Versioned quadratic PIC grid rebuild, current-grid rigid contact exchange and one particle gather.",
    reference=("create", "rebuild", "run", "gather"),
    kernel=("build", "ExchangeKernel", "emit"),
    static=("STAGES", "FIELDS", "REBUILD", "BINDING", "GATHER"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
