"""Position and rotation error of every equality constraint, read from the solved constraint rows.

A host reduction of the equality rows the step already wrote (``efc_pos``); no kernel. Each equality kind
owns a fixed block of rows in row order: connect 3 translation rows, weld 3 translation rows then 3
rotation rows, joint and tendon 1 row. ``sim.query('equality_violation', eq_ids=...)`` reaches it.
"""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="equality_violation",
    summary="Position and rotation error of every equality constraint, read from the solved constraint rows.",
    reference=("equality_violation",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)
