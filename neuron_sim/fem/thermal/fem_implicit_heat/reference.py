"""Matrix-free backward Euler heat balance on linear tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.core.fem_tet_deformation import _edges


class FemImplicitHeat(NamedTuple):
    nodal_capacity: np.ndarray
    temperature: np.ndarray
    boundary_heat: np.ndarray
    residual: np.ndarray


def fem_implicit_heat(
    reference, tets, conductivity, heat_capacity, temperature, dt, iterations, *,
    source=0, fixed=False, fixed_temperature=None, active=True,
) -> FemImplicitHeat:
    """Take exactly `iterations` damped Jacobi sweeps starting at the old temperature.

    Conductivity, volumetric heat capacity, source power per volume and active
    broadcast to (env, tet); dt to (env,). Exterior faces are insulated.
    Fixed nodes take fixed_temperature (default: old value) before sweep zero.
    Temperature and outputs have shape (env, node); fixed and its target
    broadcast to that shape. Repeated corners and zero volumes are ignored.

    For A = C + dt K and b = C T_old + dt Q, residual is b - A T on free
    nodes. Boundary heat is A T - b on fixed nodes (positive into the body).
    Zero capacity leaves a conduction equation; zero diagonal holds the old
    temperature without discarding any unbalanced load. Zero dt is a no-op.
    The Jacobi weight is 1/4: by Cauchy-Schwarz each four-corner gradient
    energy is bounded by four times its diagonal quadratic form.
    """
    if reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError('expected reference (node, 3)')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedron indices (tet, 4)')
    if np.any(tets < 0) or np.any(tets >= len(reference)):
        raise IndexError('tetrahedron node index out of bounds')
    if temperature.ndim != 2 or temperature.shape[1] != len(reference):
        raise ValueError('expected temperature (env, node)')
    dtype = reference.dtype
    if dtype not in (np.float32, np.float64) or temperature.dtype != dtype:
        raise TypeError('reference and temperature must share a float32 or float64 dtype')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    nenv = len(temperature)
    active = np.broadcast_to(active, (nenv, len(tets)))
    fixed = np.broadcast_to(fixed, temperature.shape)
    if active.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean active and fixed masks')
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))[:, None]
    target = temperature if fixed_temperature is None else np.asarray(fixed_temperature, dtype=dtype)
    updated = np.where(fixed & (dt > 0), np.broadcast_to(target, temperature.shape), temperature)

    first, second, third = np.moveaxis(_edges(reference, tets), -1, 0)
    normals = np.stack((np.cross(second, third), np.cross(third, first), np.cross(first, second)), axis=1)
    determinant = np.sum(first * normals[:, 0], axis=-1)
    valid = (determinant != 0) & np.all(np.diff(np.sort(tets, axis=1), axis=1) != 0, axis=1)
    env, elem = np.nonzero(active & valid)
    nodes = (env[:, None], tets[elem])
    volume = np.abs(determinant[elem]) / 6
    gradients = normals[elem] / determinant[elem, None, None]

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), active.shape)[env, elem]

    conductivity, heat_capacity, source = map(field, (conductivity, heat_capacity, source))
    if not all(np.isfinite(value).all() for value in (
        determinant, temperature, updated, conductivity, heat_capacity, source, dt,
    )):
        raise ValueError('expected finite thermal inputs and geometry')
    if any(np.any(value < 0) for value in (conductivity, heat_capacity, dt)):
        raise ValueError('expected nonnegative conductivity, heat capacity and dt')

    def assemble(local):
        total = np.zeros_like(temperature)
        np.add.at(total, nodes, local)
        return total

    capacity = assemble((volume * heat_capacity / 4)[:, None])
    supplied = dt * assemble((volume * source / 4)[:, None])
    weight = (dt[env, 0] * volume * conductivity)[:, None]
    basis = np.concatenate((-gradients.sum(axis=1, keepdims=True), gradients), axis=1)
    diagonal = capacity + assemble(weight * np.sum(basis * basis, axis=-1))
    free = ~fixed & (diagonal > 0) & (dt > 0)

    def balance(values):
        local = values[nodes]
        gradient = np.einsum('ei,eij->ej', local[:, 1:] - local[:, :1], gradients)
        conducted = weight * np.einsum('ej,eij->ei', gradient, basis)
        return supplied - capacity * (values - temperature) - assemble(conducted)

    residual = balance(updated)
    for _ in range(iterations):
        moving = free & (residual != 0)
        updated[moving] += (residual[moving] / diagonal[moving]) / 4
        residual = balance(updated)
    return FemImplicitHeat(capacity, updated, np.where(fixed, -residual, 0), np.where(fixed, 0, residual))
