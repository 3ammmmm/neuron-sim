from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import ContactLayout

OPERATOR = Operator(
    name="single_candidate_lookup",
    summary="Find the static in-group position of a contact identity with exactly one candidate.",
    reference=(),
    kernel=(),
    static=(),
    host=("candidate_position",),
    device_entry=None,
    status="reference",
    internal=True,
)


def candidate_position(layout: ContactLayout, geom1: int, geom2: int, dim: int) -> int | None:
    """Return the static in-group position, or None for an unsupported contact identity."""
    matches = layout.candidates.get((*sorted((geom1, geom2)), dim), ())
    if len(matches) != 1:
        return None
    pair, candidate, width = matches[0]
    if width != 1 or layout.families[layout.pair_family[pair]].name.startswith('hfield_'):
        return None

    count = position = 0
    for (*_, group_dim), ranges in layout.candidates.items():
        if group_dim == dim:
            for _, start, size in ranges:
                count += size
                if start < candidate:
                    position += size
    return position if count == (layout.contact_dim == dim).sum() else None
