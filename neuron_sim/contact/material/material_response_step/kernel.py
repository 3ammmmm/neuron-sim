"""Named kernel entry for the material phase."""

import nki as nki

from neuron_sim.contact.material import contact_material_dispatch

BINDING = contact_material_dispatch.BINDING


def build(model, G=1):
    return contact_material_dispatch.build(model, G)
