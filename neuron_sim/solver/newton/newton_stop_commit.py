"""Resident, per-environment Newton end-of-round writeback."""

import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv

OPERATOR = Operator(
    name="newton_stop_commit",
    summary="Resident per-environment Newton end-of-round writeback.",
    reference=(),
    kernel=("emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, active, state, candidate):
    """Update initialized (qacc, efc_force, solver_niter) tiles in place.

    active is the int32 0/1 bit at ENTRY to the round producing candidate,
    not the decision to enter the next round. Counts stay int32; qacc and
    efc_force are float32. Candidates must not alias state.
    All tiles belong to the caller; lower the fused stream with execute_ops.
    """
    if active.shape != (1, 1) or len(state) != 3 or len(candidate) != 3 or state[2].shape != (1, 1):
        raise ValueError('expected a scalar activity bit, two vectors and a scalar count per environment')
    for dest, src in zip(state, candidate, strict=True):
        if src.shape != dest.shape or cx.dtypes[src.slot] != cx.dtypes[dest.slot]:
            raise ValueError('candidate must match resident tile')
        if all(dest.shape):
            cx.ops.append(('newton_commit', dest.ref(), src.ref(), active.ref()))
            cx.instructions['Vector'] += 1


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for op, dest, src, mask in ops:
        if op == 'newton_commit':
            dst = _conv._view(slots, dest)
            predicate = _conv._view(slots, mask).view(nl.uint32)
            for axis in (2, 3):
                if dst.shape[axis] != 1:
                    predicate = predicate.broadcast(axis, dst.shape[axis])
            nisa.tensor_copy_predicated(dst=dst, src=_conv._view(slots, src), predicate=predicate)
        else:
            lower(slots, ((op, dest, src, mask),))
