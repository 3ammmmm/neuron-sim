"""Fixed-load sliding correction for contacts between moving surfaces."""

from typing import NamedTuple

import numpy as np

from neuron_sim.solver.noslip.noslip_sweep.reference import noslip_sweep


class ConveyorResult(NamedTuple):
    impulse: np.ndarray
    cvel: np.ndarray
    target: np.ndarray
    slip: np.ndarray
    work: np.ndarray


def noslip_conveyor(cvel, inv_mass, inv_inertia, body_id, arm, frame, surface_xmat, surface_vel,
                    normal_impulse, friction, valid, iterations):
    """Scan contacts in slot order from zero tangential correction.

    World COM cvel (E,B,6; angular then linear), inv_mass (E,B), world
    inv_inertia (E,B,3,3), distinct body_id pairs (E,C,2) and world arms
    (E,C,2,3) follow pgs_body_response. frame (E,C,3,3) has orthonormal
    world rows n,t1,t2. Each endpoint's surface_xmat (E,C,2,3,3) maps
    local surface_vel (E,C,2,3) to world. Fixed nonnegative normal_impulse,
    friction and boolean valid have shape (E,C). Floats share precision.

    impulse (E,C,2) acts on body 2, with its opposite on body 1. target
    is the desired second-minus-first rigid point speed in the tangents;
    slip is final point speed minus target, even without budget or response.
    work (E,C) is signed drive work, impulse dot target, not kinetic gain.
    Invalid slots return zeros. The last generalized speed is a constant
    one with zero response, so the sweep evaluates J v - target directly.
    """
    nenv, ncon = valid.shape
    nbody = cvel.shape[1]
    env, slot = np.nonzero(valid)
    tangent = frame[env, slot, 1:]
    world = np.einsum('nsij,nsj->nsi', surface_xmat[env, slot], surface_vel[env, slot])
    target = np.zeros((nenv, ncon, 2), dtype=cvel.dtype)
    target[env, slot] = np.einsum('nij,nj->ni', tangent, world[:, 0] - world[:, 1])

    qvel = np.ones((nenv, 6 * nbody + 1), dtype=cvel.dtype)
    qvel[:, :-1] = cvel.reshape(nenv, 6 * nbody)
    jac = np.zeros((nenv, ncon, 2, qvel.shape[1]), dtype=cvel.dtype)
    jac[..., -1] = -target
    response = np.zeros_like(jac)
    rows = jac[..., :-1].reshape(nenv, ncon, 2, nbody, 6)
    changes = response[..., :-1].reshape(rows.shape)
    for side, sign in enumerate((-1, 1)):
        body = body_id[env, slot, side]
        linear = sign * tangent
        angular = np.cross(arm[env, slot, side, None], linear)
        rows[env, slot, :, body, :3] = angular
        rows[env, slot, :, body, 3:] = linear
        changes[env, slot, :, body, :3] = np.einsum('nij,nrj->nri', inv_inertia[env, body], angular)
        changes[env, slot, :, body, 3:] = inv_mass[env, body, None, None] * linear

    impulse, _, velocity, _ = noslip_sweep(
        qvel, normal_impulse, jac, response.swapaxes(-1, -2), friction, np.zeros_like(target), valid, iterations
    )
    result = velocity[:, :-1].reshape(cvel.shape)
    fixed = (inv_mass == 0) & ~inv_inertia.any(axis=(-2, -1))
    result[fixed] = cvel[fixed]
    slip = np.einsum('ecrj,ej->ecr', jac, velocity)
    work = np.sum(impulse * target, axis=-1)
    return ConveyorResult(impulse, result, target, slip, work)
