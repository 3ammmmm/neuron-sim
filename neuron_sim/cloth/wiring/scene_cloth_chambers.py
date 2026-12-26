"""Compile named chamber declarations against the attached cloth model.

``sim.tool('scene_cloth_chambers', chambers=..., openings=...)`` calls ``load_cloth_chambers`` with the
material reference points and material faces of the attached cloth model; face numbers in the
declarations are material face rows. The returned ``ClothChambers`` tables give the chamber constants of
the cloth chamber terms.
"""

from neuron_sim.cloth.core import scene_cloth_chambers
from neuron_sim.cloth.wiring import _glue


def run(sim, chambers, openings=()):
    model, _ = _glue.cloth(sim)
    return scene_cloth_chambers.load_cloth_chambers(model.reference, model.binding.initial.faces, chambers,
                                                    openings)
