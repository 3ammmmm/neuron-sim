"""Replace central mass properties without advancing a sleeping world."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math


class MassChangeResult(NamedTuple):
    body_mass: np.ndarray
    body_ipos: np.ndarray
    body_inertia: np.ndarray
    xpos: np.ndarray
    inertia: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    changed: np.ndarray
    bad: np.ndarray
    wake: np.ndarray
    quiet_time: np.ndarray
    asleep: np.ndarray


def _world(axes, moments):
    return (axes * moments[..., None, :]) @ axes.swapaxes(-1, -2)


def run(body_island, dynamic, quiet_time, asleep, xpos, xquat, velocity, omega,
        body_mass, body_ipos, body_inertia, *, selected, new_mass, new_ipos, new_inertia,
        preserve_momentum, body_iquat=None) -> MassChangeResult:
    """Apply one atomic replacement per selected dynamic (environment, body).

    xpos and velocity describe the world COM, omega is in world axes. The
    body frame stays put. ipos is body-local, inertia holds three principal
    moments about the COM. Unit wxyz xquat maps body to world; optional
    body_iquat maps unchanged principal axes to body (default identity).
    All fields start with (nenv, nbody). Current properties are valid;
    fixed and zero-mass bodies ignore requests. bad marks rejected records.
    Current nonnegative island labels come from sleep_island_remap; negative
    labels are singletons. Only actual changes reset sleep history.
    """
    shape = body_island.shape
    if body_island.ndim != 2 or body_island.dtype.kind != 'i':
        raise ValueError('expected signed (nenv, nbody) island labels')
    for mask in (dynamic, asleep, selected, preserve_momentum):
        if mask.shape != shape or mask.dtype != bool:
            raise ValueError('expected per-body boolean masks')
    dtype = body_mass.dtype
    if dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64')
    vectors = (xpos, velocity, omega, body_ipos, body_inertia, new_ipos, new_inertia)
    quats = (xquat,) if body_iquat is None else (xquat, body_iquat)
    for fields, tail in (((quiet_time, body_mass, new_mass), ()), (vectors, (3,)), (quats, (4,))):
        if any(field.shape != shape + tail or field.dtype != dtype for field in fields):
            raise ValueError('inconsistent body field shape or dtype')

    rotation = _math.quat_to_mat(xquat)
    axes = rotation if body_iquat is None else rotation @ _math.quat_to_mat(body_iquat)
    inertia = _world(axes, body_inertia)
    moving = dynamic & (body_mass > 0)
    request = selected & moving
    small, middle, large = np.sort(new_inertia, axis=-1).transpose(2, 0, 1)
    with np.errstate(over='ignore', invalid='ignore'):
        valid = (np.isfinite(new_mass) & (new_mass > 0) & np.isfinite(new_ipos).all(-1)
                 & np.isfinite(new_inertia).all(-1) & (small > 0) & (large <= small + middle))
    bad = request & ~valid
    different = ((new_mass != body_mass) | (new_ipos != body_ipos).any(-1)
                 | (new_inertia != body_inertia).any(-1))
    index = np.nonzero(request & valid & different)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        shift = (rotation[index] @ (new_ipos[index] - body_ipos[index])[..., None])[..., 0]
        position = xpos[index] + shift
        world = _world(axes[index], new_inertia[index])
        lower, failed = _chol.factor(world)
        keep = preserve_momentum[index]
        linear, spin = velocity[index], omega[index]
        momentum = body_mass[index][keep, None] * linear[keep]
        angular = (inertia[index][keep] @ spin[keep, :, None])[..., 0]
        linear[keep] = momentum / new_mass[index][keep, None]
        spin[keep] = _chol.solve(lower[keep], angular - np.cross(shift[keep], momentum))
    failed |= ~np.isfinite(world).all(axis=(1, 2))
    for field in (position, linear, spin):
        failed |= ~np.isfinite(field).all(-1)
    bad[index] = failed
    changed = request & different & ~bad
    result_xpos, result_velocity, result_omega = xpos.copy(), velocity.copy(), omega.copy()
    result_xpos[changed] = position[~failed]
    result_velocity[changed] = linear[~failed]
    result_omega[changed] = spin[~failed]
    inertia[changed] = world[~failed]

    same = body_island[:, :, None] == body_island[:, None, :]
    wake = changed | (moving & (body_island >= 0) & (same & changed[:, None, :]).any(-1))
    return MassChangeResult(np.where(changed, new_mass, body_mass),
                            np.where(changed[..., None], new_ipos, body_ipos),
                            np.where(changed[..., None], new_inertia, body_inertia),
                            result_xpos, inertia, result_velocity, result_omega, changed, bad, wake,
                            np.where(wake, 0, quiet_time), asleep & ~wake)
