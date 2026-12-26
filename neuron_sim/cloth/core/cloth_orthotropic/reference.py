"""Orthotropic membrane energy and internal forces in material coordinates."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.core.cloth_tension_field.reference import cloth_tension_field
from neuron_sim.cloth.core.surface_green_strain import surface_green_strain


class ClothOrthotropic(NamedTuple):
    warp_energy: np.ndarray
    weft_energy: np.ndarray
    shear_energy: np.ndarray
    force: np.ndarray
    node_force: np.ndarray
    valid: np.ndarray


def cloth_orthotropic(
    reference: np.ndarray, current: np.ndarray, faces: np.ndarray, warp, weft, shear, *, tension_field=False
) -> ClothOrthotropic:
    """Evaluate static material triangles (F, 3, 2) on positions (E, V, 3).

    Material rows follow faces (F, 3); u and v denote warp and weft.
    Each stiffness broadcasts to (E, F). Energies are A*k*s²/2 for
    Green strains s = Euu, Evv and engineering shear 2*Euv, respectively.
    A is unsigned reference area; the material map retains orientation.
    Per-face energies and validity have shape (E, F). Force is the negative
    gradient in face order (E, F, 3, 3), node_force its sum in vertex order.
    Reference angle sine <= dtype epsilon or zero edges give zero outputs.
    With tension_field, the stress passes through cloth_tension_field and the
    forces are its tension-only forces; the energies stay unrelaxed.
    """
    if current.ndim != 3 or current.shape[-1] != 3:
        raise ValueError('expected positions (env, vertex, 3)')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= current.shape[1]):
        raise IndexError('face vertex out of bounds')
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected material coordinates (face, 3, 2)')
    if reference.dtype != current.dtype or current.dtype not in (np.float32, np.float64):
        raise TypeError('expected matching float32 or float64 coordinates')

    first, second = np.moveaxis(reference[:, 1:] - reference[:, :1], 1, 0)
    det = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    scale = np.hypot.reduce(first, axis=1) * np.hypot.reduce(second, axis=1)
    valid = np.abs(det) > np.finfo(current.dtype).eps * scale
    inverse = np.stack((second[:, ::-1], first[:, ::-1]), axis=1)
    inverse[:, 0, 1] *= -1
    inverse[:, 1, 0] *= -1
    inverse /= np.where(valid, det, 1)[:, None, None]
    inverse[~valid] = 0

    points = current[:, faces]
    edges = points[:, :, 1:] - points[:, :, :1]
    gradient = edges.swapaxes(-1, -2) @ inverse
    strain = surface_green_strain(gradient, valid)
    modes = np.stack((strain[..., 0, 0], strain[..., 1, 1], 2 * strain[..., 0, 1]), axis=-1)
    shape = modes.shape[:2]
    stiffness = np.stack([np.broadcast_to(np.asarray(value, dtype=current.dtype), shape)
                          for value in (warp, weft, shear)], axis=-1)
    if np.any(stiffness < 0):
        raise ValueError('expected nonnegative stiffness')
    stress = stiffness * modes * (0.5 * np.abs(det))[:, None]
    energy = 0.5 * stress * modes
    tensor = stress[..., [0, 2, 2, 1]].reshape(*shape, 2, 2)
    if tension_field:
        relaxed = cloth_tension_field(reference, current, faces, (stiffness * modes)[..., [0, 2, 2, 1]].reshape(
            *shape, 2, 2))
        return ClothOrthotropic(*np.moveaxis(energy, -1, 0), relaxed.force, relaxed.node_force,
                                np.broadcast_to(valid, shape))
    derivative = inverse @ (gradient @ tensor).swapaxes(-1, -2)
    force = np.concatenate((derivative.sum(axis=2, keepdims=True), -derivative), axis=2)
    node_force = np.zeros_like(current)
    np.add.at(node_force, (slice(None), faces), force)
    return ClothOrthotropic(*np.moveaxis(energy, -1, 0), force, node_force, np.broadcast_to(valid, shape))
