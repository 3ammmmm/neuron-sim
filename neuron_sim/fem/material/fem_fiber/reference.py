"""Tension-only fiber reinforcement for linear tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.material.fem_first_piola import fem_first_piola
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients


class FemFiber(NamedTuple):
    stretch: np.ndarray
    energy: np.ndarray
    second_piola: np.ndarray
    first_piola: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray


def fem_fiber(reference, tets, current, direction, stiffness, prestretch) -> FemFiber:
    """Return fiber-only response for reference (node, 3) and current (env, node, 3).

    Normalize each material direction (tet, 3) to a. For geometric stretch
    L = |F a|, element energy is V0 k max(p L - 1, 0)^2 / 2. Stiffness k
    and prestretch p are (tet,); p > 1 tensions the reference configuration.
    Stretch and energy are (env, tet), stresses (env, tet, 3, 3). World
    forces follow tets order (env, tet, 4, 3) and current node order.
    """
    gradient, volume, _ = tet_gradients(reference, tets, current)
    count = len(tets)
    if direction.shape != (count, 3) or stiffness.shape != (count,) or prestretch.shape != (count,):
        raise ValueError('expected direction (tet, 3), stiffness and prestretch (tet,)')
    if any(field.dtype != current.dtype for field in (direction, stiffness, prestretch)):
        raise TypeError('fiber parameters must match coordinate dtype')
    length = np.linalg.norm(direction, axis=-1)
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError('expected finite nonzero fiber directions')
    if not np.all(np.isfinite(stiffness) & (stiffness >= 0)) or not np.all(np.isfinite(prestretch) & (prestretch > 0)):
        raise ValueError('expected finite nonnegative stiffness and finite positive prestretch')

    axis = direction / length[:, None]
    stretch = np.linalg.norm((gradient @ axis[..., None])[..., 0], axis=-1)
    extension = np.maximum(prestretch * stretch - 1, 0)
    tension = stiffness * extension
    energy = 0.5 * volume * tension * extension
    scale = np.divide(prestretch * tension, stretch, out=np.zeros_like(stretch), where=extension > 0)
    second = scale[..., None, None] * (axis[:, :, None] * axis[:, None, :])
    first = fem_first_piola(gradient, second, True)
    local = fem_element_force(reference, tets, first, True)
    nodal = np.zeros_like(current)
    np.add.at(nodal, (slice(None), tets), local)
    return FemFiber(stretch, energy, second, first, local, nodal)
