"""Select the Newton starting acceleration from two evaluated candidate costs.

For fusion, emit into the caller's Context and lower with execute_ops. The
four input tiles are borrowed; the returned acceleration tile is caller-owned.
"""

from dataclasses import replace

from neuron_sim.ops.operator import Operator
from neuron_sim.solver.cg import cg_start_select as _cg_start_select

OPERATOR = Operator(
    name="newton_start",
    summary="Choose the Newton starting acceleration from two evaluated candidate costs.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = replace(_cg_start_select.BINDING, segment='_newton_start')
emit = _cg_start_select.emit
execute_ops = _cg_start_select.execute_ops


def build(m, G=1):
    return m.cache((__name__, G), lambda: replace(_cg_start_select.build(m, G), segment=BINDING.segment))
