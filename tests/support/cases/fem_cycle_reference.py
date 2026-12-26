"""Dense float64 tetrahedral reference, independent of the FEM segments."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Mesh:
    volume: np.ndarray
    basis: np.ndarray
    mass: np.ndarray
    lame_lambda: np.ndarray
    lame_mu: np.ndarray
    bulk: np.ndarray
    shear: np.ndarray


def assemble(reference, tets, material, valid):
    """Embed each affine interpolant and consistent mass block in global node space."""
    affine = np.column_stack((np.ones(len(reference)), reference))[tets]
    volume = abs(np.linalg.det(affine)) / 6
    restrict = np.eye(len(reference))[tets]
    basis = np.linalg.solve(affine, restrict)[:, 1:]
    lame_lambda, lame_mu, bulk, shear, density = material.astype(float)
    blocks = restrict.transpose(0, 2, 1) @ ((1 + np.eye(4)) / 20) @ restrict
    mass = np.einsum('et,tij->eij', valid * volume * density, blocks)
    return Mesh(volume, basis, mass, lame_lambda, lame_mu, bulk, shear)


def _trace(tensor):
    return np.trace(tensor, axis1=-2, axis2=-1)[..., None, None]


def forces(mesh, position, valid, velocity=None):
    """Return deformation, strain, stress and separate global force rows per tet."""
    gradient = np.swapaxes(mesh.basis @ position[:, None], -1, -2) * valid[..., None, None]
    metric = gradient.swapaxes(-1, -2) @ gradient
    strain = (metric - valid[..., None, None] * np.eye(3)) / 2
    stress = mesh.lame_lambda[:, None, None] * _trace(strain) * np.eye(3) + 2 * mesh.lame_mu[:, None, None] * strain
    if velocity is not None:
        product = (mesh.basis @ velocity[:, None]) @ gradient
        rate = (product + product.swapaxes(-1, -2)) / 2
        pressure = (mesh.bulk - 2 * mesh.shear / 3)[:, None, None] * _trace(rate)
        stress += pressure * np.eye(3) + 2 * mesh.shear[:, None, None] * rate
    rows = -mesh.volume[:, None, None] * (mesh.basis.swapaxes(-1, -2) @ stress @ gradient.swapaxes(-1, -2))
    return gradient, strain, stress, rows


@dataclass(frozen=True)
class Frame:
    position: np.ndarray
    velocity: np.ndarray
    reaction: np.ndarray
    gradient: np.ndarray
    strain: np.ndarray
    rows: np.ndarray
    load: np.ndarray


def explicit(mesh, position, velocity, acceleration, valid, fixed, dt):
    gradient, strain, _, rows = forces(mesh, position, valid, velocity)
    load = mesh.mass @ acceleration
    total = rows.sum(axis=1) + load
    mass = mesh.mass.sum(axis=-1)
    mobile = ~fixed & (mass > 0)
    speed = velocity.copy()
    speed[mobile] += dt * total[mobile] / mass[mobile, None]
    current = position.copy()
    current[~fixed] += dt * speed[~fixed]
    reaction = np.where(fixed[..., None], -total, 0)
    return Frame(current, speed, reaction, gradient, strain, rows, load)


def _hessian(mesh, gradient, stress, valid):
    """Second variation of StVK energy in global (node, component) order."""
    pushed = gradient @ mesh.basis
    geometric = mesh.basis.swapaxes(-1, -2) @ stress @ mesh.basis
    gram = mesh.basis.swapaxes(-1, -2) @ mesh.basis
    left = gradient @ gradient.swapaxes(-1, -2)
    weight = valid * mesh.volume
    blocks = np.einsum('et,etij,ab->eiajb', weight, geometric, np.eye(3))
    blocks += np.einsum('et,etai,etbj->eiajb', weight * mesh.lame_lambda, pushed, pushed)
    blocks += np.einsum('et,etaj,etbi->eiajb', weight * mesh.lame_mu, pushed, pushed)
    blocks += np.einsum('et,tij,etab->eiajb', weight * mesh.lame_mu, gram, left)
    size = 3 * mesh.basis.shape[-1]
    return blocks.reshape(len(valid), size, size)


def backward(mesh, position, velocity, external, valid, fixed, dt):
    """One backward Euler Newton correction with prescribed axes removed before solving."""
    predicted = position + dt * np.where(fixed, 0, velocity)
    gradient, _, stress, rows = forces(mesh, predicted, valid)
    mass = mesh.mass.sum(axis=-1)
    system = dt**2 * _hessian(mesh, gradient, stress, valid)
    diagonal = np.arange(system.shape[-1])
    system[:, diagonal, diagonal] += mass.repeat(3, axis=1)
    rhs = dt * (rows.sum(axis=1) + external)
    delta = np.zeros_like(velocity)
    systems = []
    for env, free in enumerate(~fixed):
        active = free.ravel()
        block = system[env][np.ix_(active, active)]
        target = rhs[env, free]
        delta[env, free] = np.linalg.solve(block, target)
        systems.append((block, target))
    speed = velocity + delta
    current = position + dt * np.where(fixed, 0, speed)
    gradient, strain, _, rows = forces(mesh, current, valid)
    total = rows.sum(axis=1) + external
    reaction = np.where(fixed, -total, 0)
    residual = np.stack((-rhs, mass[..., None] * delta - dt * total), axis=1)
    return Frame(current, speed, reaction, gradient, strain, rows, external), systems, np.where(
        fixed[:, None], 0, residual
    )
