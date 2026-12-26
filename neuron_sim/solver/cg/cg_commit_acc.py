"""Commit a CG candidate using the participation bit on entry to the round."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cg_commit_acc",
    summary="Commit a CG candidate acceleration where the entry participation bit is set.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, active, qacc, candidate):
    """Return a new [128,G,nv,1] tile; inputs stay owned by the caller."""
    dofs, width = qacc.shape
    if width != 1 or candidate.shape != qacc.shape or active.shape != (1, 1):
        raise ValueError('expected a per-environment bit and two matching qacc vectors')
    result = cx.temp(dofs, 1)
    if dofs:
        cx.issue('copy', result, qacc)
    for dof in range(dofs):
        cx.issue('copy_if', result.rows(dof, 1), candidate.rows(dof, 1), active)
    return result
