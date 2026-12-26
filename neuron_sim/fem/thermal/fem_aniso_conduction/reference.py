"""Material-frame anisotropic conduction on linear tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.core.fem_tet_deformation import _edges


class FemAnisoConduction(NamedTuple):
    invalid_tets: np.ndarray
    reference_tensor: np.ndarray
    current_tensor: np.ndarray
    temperature_gradient: np.ndarray
    heat_flux: np.ndarray
    element_heat: np.ndarray
    nodal_heat: np.ndarray
    fixed_heat: np.ndarray
    temperature: np.ndarray


def _geometry(edges):
    first, second, third = np.moveaxis(edges, -1, 0)
    cofactors = np.stack((np.cross(second, third), np.cross(third, first), np.cross(first, second)), axis=-2)
    determinant = np.sum(first * cofactors[..., 0, :], axis=-1)
    inverse = cofactors / np.where(determinant == 0, 1, determinant)[..., None, None]
    return determinant, inverse


def fem_aniso_conduction(
    reference, tets, current, axes, conductivity, nodal_capacity, temperature, dt, *, fixed=False,
) -> FemAnisoConduction:
    """Advance (env, node) temperatures by one insulated forward Euler step.

    Reference (node, 3) and current (env, node, 3) use the same node IDs.
    Orthonormal columns of axes (..., 3, 3) and principal conductivities
    (..., 3) broadcast over (env, tet). K0 = axes diag(k) axes.T is per
    reference configuration; K = F K0 F.T / det(F) is spatial. Gradient
    and Fourier flux are spatial. Collapsed or inverted mappings contribute
    zero and are flagged per environment; either local winding is valid.

    Heat is positive into a node, integrated over dt (scalar or per env).
    element_heat follows tets corner order. nodal_heat excludes fixed_heat,
    the thermostat's balancing input. Zero-capacity nodes retain temperature
    but still report incident heat. Capacity and fixed broadcast over nodes.
    """
    if reference.ndim != 2 or reference.shape[1] != 3 or current.ndim != 3 or current.shape[1:] != reference.shape:
        raise ValueError('expected reference (node, 3) and current (env, node, 3)')
    if temperature.shape != current.shape[:2]:
        raise ValueError('expected temperature (env, node)')
    dtype = reference.dtype
    if dtype not in (np.float32, np.float64) or current.dtype != dtype or temperature.dtype != dtype:
        raise TypeError('coordinates and temperature must share a float32 or float64 dtype')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tets (tet, 4)')
    if np.any(tets < 0) or np.any(tets >= len(reference)):
        raise IndexError('tetrahedron node index out of bounds')

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    batch = (len(current), len(tets))
    axes = field(axes, (*batch, 3, 3))
    conductivity = field(conductivity, (*batch, 3))
    capacity = field(nodal_capacity, temperature.shape)
    dt = field(dt, (len(current),))
    fixed = np.broadcast_to(fixed, temperature.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')
    inputs = (reference, current, axes, conductivity, capacity, temperature, dt)
    if not all(np.isfinite(value).all() for value in inputs):
        raise ValueError('expected finite inputs')
    if any(np.any(value < 0) for value in (conductivity, capacity, dt)):
        raise ValueError('expected nonnegative conductivity, capacity and dt')
    transpose = axes.swapaxes(-1, -2)
    if np.any(abs(transpose @ axes - np.eye(3, dtype=dtype)) > 16 * np.finfo(dtype).eps):
        raise ValueError('expected orthonormal material axes')

    order = np.argsort(tets, axis=1)
    nodes = np.take_along_axis(tets, order, axis=1)
    det_ref, inv_ref = _geometry(_edges(reference, nodes))
    spatial_edges = _edges(current, nodes)
    det_cur, inv_cur = _geometry(spatial_edges)
    valid = (det_ref != 0) & (det_cur != 0) & ((det_ref > 0) == (det_cur > 0))
    deformation = spatial_edges @ inv_ref
    jacobian = np.divide(det_cur, det_ref, out=np.ones_like(det_cur), where=valid)
    material = (axes * conductivity[..., None, :]) @ transpose
    material = np.where(valid[..., None, None], material, 0)
    spatial = (deformation @ material @ deformation.swapaxes(-1, -2)) / jacobian[..., None, None]

    local = temperature[:, nodes]
    gradients = np.where(valid[..., None, None], inv_cur, 0)
    gradient = np.einsum('...i,...ij->...j', local[..., 1:] - local[..., :1], gradients)
    flux = -np.einsum('...ij,...j->...i', spatial, gradient)
    heat = (dt[:, None] * abs(det_cur) / 6)[..., None] * np.einsum('...ij,...j->...i', gradients, flux)
    heat = np.concatenate((-heat.sum(axis=-1, keepdims=True), heat), axis=-1)
    element_heat = np.take_along_axis(heat, np.argsort(order, axis=1)[None], axis=-1)
    nodal_heat = np.zeros_like(temperature)
    np.add.at(nodal_heat, (np.arange(len(current))[:, None, None], nodes), heat)
    fixed_heat = np.where(fixed, -nodal_heat, 0)
    free = ~fixed & (capacity > 0) & (nodal_heat != 0)
    updated = temperature.copy()
    updated[free] += nodal_heat[free] / capacity[free]
    return FemAnisoConduction(~valid, material, spatial, gradient, flux, element_heat, nodal_heat, fixed_heat, updated)
