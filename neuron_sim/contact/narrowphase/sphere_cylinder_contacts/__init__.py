"""Contact of a single sphere and cylinder pair."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sphere_cylinder_contacts",
    summary="Validity, distance, position and frame of the contact between one sphere and one cylinder.",
    reference=("contacts",),
    kernel=("emit_contacts",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
