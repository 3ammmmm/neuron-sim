"""Replace central mass properties without advancing a sleeping world."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sleep_mass_change",
    summary="Apply atomic per-body mass property edits and wake the islands of the changed bodies.",
    reference=("MassChangeResult", "run"),
    kernel=("build", "BINDING", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
)
