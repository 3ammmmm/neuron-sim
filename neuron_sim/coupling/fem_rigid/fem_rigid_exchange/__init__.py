"""Exchange loads at tetrahedral material points and rigid COM-relative anchors."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_rigid_exchange",
    summary="Exchange current-frame loads at fixed material bindings without advancing state.",
    reference=("bind", "run"),
    kernel=("build", "emit"),
    static=("STAGES", "READS", "WRITES", "FIELDS", "BINDING", "ExchangeData", "make_data", "validate"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
