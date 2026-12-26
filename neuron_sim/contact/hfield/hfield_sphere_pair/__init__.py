"""One height field against one sphere, as fixed-order prism records."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="hfield_sphere_pair",
    summary="Fixed-order prism contact records of one height field against one sphere.",
    reference=("PrismContacts", "hfield_sphere_pair"),
    kernel=("build", "PrismContacts", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
