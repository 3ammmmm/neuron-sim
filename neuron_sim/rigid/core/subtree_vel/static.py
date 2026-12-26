"""Model-only declarations; safe to import during simulator dispatch."""

import numpy as np

from neuron_sim.types import Binding

BINDING = Binding("subtree_vel", ("cvel", "xipos", "ximat", "subtree_com"),
                  ("subtree_linvel", "subtree_angmom"))
MIN_MASS = 1e-15


def coefficients(model):
    return (model.body_mass, model.body_subtreemass,
            1 / np.maximum(model.body_subtreemass, MIN_MASS), model.body_inertia)
