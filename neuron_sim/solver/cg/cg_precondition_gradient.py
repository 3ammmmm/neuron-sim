"""Mass preconditioner for a CG gradient already resident in the caller's Context."""

from neuron_sim.ops.operator import Operator
from neuron_sim.rigid.core.solve_m.kernel import emit_solve

OPERATOR = Operator(
    name="cg_precondition_gradient",
    summary="Mass-preconditioned CG gradient emitted into the caller's instruction stream.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, qLD, qLDiagInv, grad):
    """Return a new caller-owned Mgrad tile; cx.model supplies the CSR tree."""
    mgrad = cx.temp(cx.model.nv, 1)
    emit_solve(cx, qLD, qLDiagInv, grad, mgrad)
    return mgrad
