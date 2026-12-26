"""Mass-orthogonal decomposition of rigid-body kinetic energy."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.shape.pbd_cluster_damping.reference import _centered
from neuron_sim.primitives.vector_math.reference import _dot


def _matvec(matrix, vector):
    """Batched matrix-vector product; works on every supported NumPy."""
    return np.einsum('...ij,...j->...i', matrix, vector)


class KineticPartition(NamedTuple):
    mass: np.ndarray
    center: np.ndarray
    center_velocity: np.ndarray
    inertia: np.ndarray
    angular_momentum: np.ndarray
    rank: np.ndarray
    angular_velocity: np.ndarray
    total: np.ndarray
    translational: np.ndarray
    rotational: np.ndarray
    internal: np.ndarray


def view_kinetic_partition(xipos, velocity, omega, mass, inertia, membership, dynamic) -> KineticPartition:
    """Fit each (environment, set) independently, without changing the snapshot.

    World COM positions, COM velocities and spins are (E,B,3); inertia is
    the symmetric PSD world tensor about each COM, (E,B,3,3). Mass and
    boolean dynamic are (B,) or (E,B). Boolean membership (E,S,B) counts
    each body slot once per set, even if poses coincide. Sets may overlap;
    neither slot identity nor fit state carries across calls.

    Only positive-mass dynamic members contribute. Empty sets return zeros.
    Outputs start with (E,S); inertia and angular momentum are about the set
    COM. The minimum-norm fit keeps eigenvalues above 3 eps times the largest.
    Energies exclude generalized-coordinate extras such as joint armature.
    """
    dtype = xipos.dtype
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in (velocity, omega, mass, inertia)):
        raise TypeError('expected matching float32 or float64 inputs')
    if xipos.ndim != 3 or xipos.shape[-1] != 3 or velocity.shape != xipos.shape or omega.shape != xipos.shape:
        raise ValueError('expected (E,B,3) positions and velocities')
    batch = xipos.shape[:2]
    if inertia.shape != (*batch, 3, 3) or any(field.shape not in (batch, batch[1:]) for field in (mass, dynamic)):
        raise ValueError('expected per-body inertia, mass and dynamic mask')
    if membership.ndim != 3 or membership.shape[::2] != batch:
        raise ValueError('expected (E,S,B) membership')
    if membership.dtype != np.bool_ or dynamic.dtype != np.bool_:
        raise TypeError('expected boolean membership and dynamic masks')
    if np.any(~np.isfinite(mass) | (mass < 0)):
        raise ValueError('expected finite nonnegative mass')

    active = membership.any(axis=1) & dynamic & (mass > 0)
    members = membership & active[:, None]
    weights = np.where(members, np.broadcast_to(mass, batch)[:, None], 0)
    total_mass = weights.sum(axis=2, keepdims=True)
    position, speed, spin = (np.where(active[..., None], field, 0) for field in (xipos, velocity, omega))
    center, radius = _centered(position, members, weights, total_mass)
    mean, relative = _centered(speed, members, weights, total_mass)
    tensor = np.where(active[..., None, None], inertia, 0)
    intrinsic = _matvec(tensor, spin)
    orbital = np.cross(radius, weights[..., None] * relative)
    momentum = (orbital + np.where(members[..., None], intrinsic[:, None], 0)).sum(axis=2)

    moment = radius.swapaxes(-1, -2) @ (weights[..., None] * radius)
    moment = 0.5 * (moment + moment.swapaxes(-1, -2))
    parallel = np.trace(moment, axis1=-2, axis2=-1)[..., None, None] * np.eye(3, dtype=dtype) - moment
    central = np.where(members[..., None, None], tensor[:, None], 0).sum(axis=2) + parallel
    values, axes = np.linalg.eigh(central)
    keep = values > 3 * np.finfo(dtype).eps * values[..., -1:]
    projected = np.einsum('...ji,...j->...i', axes, momentum)
    fit = _matvec(axes, np.divide(projected, values, out=np.zeros_like(values), where=keep))

    def energy(linear, angular):
        body = weights * _dot(linear, linear) + _dot(angular, _matvec(tensor[:, None], angular))
        return 0.5 * np.where(members, body, 0).sum(axis=2)

    total = energy(speed[:, None], spin[:, None])
    translation = 0.5 * total_mass[..., 0] * _dot(mean, mean)
    rotation = 0.5 * _dot(fit, momentum)
    internal = energy(relative - np.cross(fit[:, :, None], radius), spin[:, None] - fit[:, :, None])
    return KineticPartition(total_mass[..., 0], center, mean, central, momentum, keep.sum(axis=-1), fit,
                            total, translation, rotation, internal)
