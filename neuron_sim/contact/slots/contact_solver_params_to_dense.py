"""Gather fixed-slot solver parameters in the current frame's C record order."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_solver_params_to_dense",
    summary="Gather fixed-slot contact solref and solimp into each environment's C record order.",
    reference=("contact_solver_params_to_dense",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def contact_solver_params_to_dense(contact_solref, contact_solimp, record_to_slot):
    """Return one field dictionary per environment, omitting dropped and padded rows."""
    retained = (slots[slots >= 0] for slots in record_to_slot)
    return tuple({'contact_solref': contact_solref[env, slots],
                  'contact_solimp': contact_solimp[env, slots]}
                 for env, slots in enumerate(retained))
