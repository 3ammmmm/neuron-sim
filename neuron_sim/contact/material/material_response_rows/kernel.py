"""Named kernel entry for the post-assembly response."""

import nki as nki

from neuron_sim.contact.material import contact_material_rows

BINDING = contact_material_rows.BINDING


def build(model, G=1):
    return contact_material_rows.build(model, G)
