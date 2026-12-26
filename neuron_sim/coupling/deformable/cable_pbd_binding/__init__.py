"""Compliant XPBD attachments between cable segments and PBD triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_pbd_binding",
    summary="Compliant XPBD attachments between cable segments and PBD triangles.",
    reference=("Nodes", "Side", "CablePbdBinding", "run"),
    kernel=("build", "Nodes", "Side", "CablePbdBinding", "BINDING", "emit", "execute", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
