"""Grouped per-environment perturbations of shared geom contact materials."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="randomize_contact_material",
    summary="Grouped per-environment perturbations of shared geom materials, with identity matching and commit.",
    reference=("randomize_contact_material",),
    kernel=("build", "FIELDS", "BINDING", "execute_ops", "emit", "prepare", "randomize_contact_material"),
    static=(),
    host=(),
    device_entry="randomize_contact_material",
    status="chip",
    internal=False,
)
