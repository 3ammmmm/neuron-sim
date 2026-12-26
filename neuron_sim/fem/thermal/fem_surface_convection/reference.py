"""Consistent surface convection on a tetrahedral mesh."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.loads.fem_surface_load.reference import _boundary


class FemSurfaceConvection(NamedTuple):
    area: np.ndarray
    face_heat: np.ndarray
    nodal_heat: np.ndarray
    environment_heat: np.ndarray
    support_heat: np.ndarray
    temperature: np.ndarray


def fem_surface_convection(tets, faces, position, temperature, capacity, ambient, coefficient, dt,
                           fixed=False, insulated=False) -> FemSurfaceConvection:
    """Advance (env, node) temperatures using current (env, node, 3) positions.

    Declare exterior triangles once, in either winding. Assign regional
    ambient, coefficient and insulated values by broadcasting to (env, face);
    omitted faces are insulated. Capacity and fixed broadcast to (env, node),
    dt to (env,). Fixed nodes prescribe their input temperature throughout.

    Area is geometric. Face and assembled nodal heat are step energies into
    the mesh before constraints. Environment heat (env,) and support heat
    (env, node) are positive when absorbed by those reservoirs.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or temperature.shape != position.shape[:2]:
        raise ValueError('expected position (env, node, 3) and temperature (env, node)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or temperature.dtype != dtype:
        raise TypeError('position and temperature must share a float32 or float64 dtype')
    nenv, nnode = temperature.shape
    for indices, width in ((tets, 4), (faces, 3)):
        if indices.ndim != 2 or indices.shape[1] != width or indices.dtype.kind not in 'iu':
            raise ValueError(f'expected integer indices with {width} columns')
        if np.any(indices < 0) or np.any(indices >= nnode):
            raise IndexError('node index out of bounds')
    selected, _ = _boundary(tets, faces)
    if len(selected) != len(faces):
        raise ValueError('convection requires exterior faces only')

    shape = (nenv, len(faces))
    ambient = np.broadcast_to(np.asarray(ambient, dtype=dtype), shape)
    coefficient = np.broadcast_to(np.asarray(coefficient, dtype=dtype), shape)
    insulated = np.broadcast_to(insulated, shape)
    fixed = np.broadcast_to(fixed, temperature.shape)
    capacity = np.broadcast_to(np.asarray(capacity, dtype=dtype), temperature.shape)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))
    if fixed.dtype != np.bool_ or insulated.dtype != np.bool_:
        raise TypeError('expected boolean fixed and insulated masks')
    if np.any(capacity[~fixed] <= 0) or np.any(coefficient < 0) or np.any(dt < 0):
        raise ValueError('require positive free capacity and nonnegative coefficient and dt')

    first, second, third = position[:, faces].transpose(2, 0, 1, 3)
    area = np.linalg.norm(np.cross(second - first, third - first), axis=-1) / 2
    scale = area * np.where(insulated, 0, coefficient) * dt[:, None]
    delta = ambient[..., None] - temperature[:, faces]
    local_heat = (delta.sum(axis=-1, keepdims=True) + delta) * (scale / 12)[..., None]
    face_heat = local_heat.sum(axis=-1)
    nodal_heat = np.zeros_like(temperature)
    np.add.at(nodal_heat, (np.arange(nenv)[:, None, None], faces), local_heat)
    support_heat = np.where(fixed, nodal_heat, 0)
    updated = temperature.copy()
    changing = ~fixed & (nodal_heat != 0)
    updated[changing] += nodal_heat[changing] / capacity[changing]
    return FemSurfaceConvection(area, face_heat, nodal_heat, -face_heat.sum(axis=1), support_heat, updated)
