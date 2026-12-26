"""Fixed-round rigid contact solve from free world velocities."""

from typing import NamedTuple

import numpy as np

from neuron_sim.solver.pgs.pgs_angular_friction.reference import pgs_angular_friction
from neuron_sim.solver.pgs.pgs_body_response.reference import pgs_body_response
from neuron_sim.solver.pgs.pgs_contact_sweep.reference import pgs_contact_sweep
from neuron_sim.solver.pgs.pgs_warmstart.reference import pgs_warmstart


class ContactHistory(NamedTuple):
    contact_id: np.ndarray
    valid: np.ndarray
    frame: np.ndarray
    impulse: np.ndarray


class RigidStep(NamedTuple):
    source: np.ndarray
    impulse: np.ndarray
    cvel: np.ndarray
    history: ContactHistory
    round_impulse: np.ndarray
    round_cvel: np.ndarray


def _warm_torque(history, source, frame, normal, friction, response):
    torque = np.zeros_like(friction)
    env, slot = np.nonzero(source >= 0)
    old = (env, source[env, slot])
    world = np.einsum('ni,nij->nj', history.impulse[old][:, 3:], history.frame[old])
    local = np.einsum('nij,nj->ni', frame[env, slot], world)
    limit = normal[env, slot, None] * friction[env, slot]
    torque[env, slot] = np.clip(local, -limit, limit)
    return np.where(response > 0, torque, 0)


def pgs_rigid_step(cvel, inv_mass, inv_inertia, body_id, arm, frame, contact_id, valid, friction,
                   iterations, history=None):
    """Solve supplied contacts; no detection, position bias or integration.

    Body inputs are free world cvel (E,B,6; angular then COM linear), inverse
    mass (E,B) and world inverse inertia (E,B,3,3). Each valid (E,C) integer
    ID names a contact with distinct body_id endpoints (E,C,2), world COM
    arms (E,C,2,3) and frame rows (E,C,3,3; normal then tangents). Positive
    impulses act on the second endpoint. Nonnegative friction (E,C,4) gives
    sliding, twist and two rolling coefficients. Floats share one precision.

    History may have a different slot count. First responding matches claim
    and reproject both local triples (point impulse then pure torque). Zero
    rounds commit this seed. Each round scans all point blocks, then all
    torque axes with the new loads. Snapshots insert a round axis after E.
    Pass only the returned history to the next frame, with new free cvel.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    nenv, ncon = valid.shape
    jac, free, matrix = pgs_body_response(body_id, frame, arm, valid, cvel, inv_mass, inv_inertia)
    diagonal = matrix.diagonal(axis1=1, axis2=2).reshape(nenv, ncon, 3)
    live = valid & (diagonal > 0).all(axis=-1)
    rows = jac.reshape(nenv, 3 * ncon, cvel.shape[1], 6)
    axes = rows[..., 3:]
    angular_response = np.einsum('ebij,erbj->erbi', inv_inertia, axes)
    if history is None:
        source = np.full(valid.shape, -1, dtype=np.intp)
        point = np.zeros_like(frame[..., 0])
        torque = np.zeros_like(point)
    else:
        source, point = pgs_warmstart(history.contact_id, history.valid, history.frame, history.impulse[..., :3],
                                      contact_id, live, frame, friction[..., 0])
        response = np.einsum('erbi,erbi->er', axes, angular_response).reshape(point.shape)
        torque = _warm_torque(history, source, frame, point[..., 0], friction[..., 1:], response)

    round_impulse = np.empty((nenv, iterations, ncon, 6), dtype=cvel.dtype)
    round_cvel = np.empty((nenv, iterations, *cvel.shape[1:]), dtype=cvel.dtype)
    fixed = (inv_mass == 0) & ~inv_inertia.any(axis=(-2, -1))
    for step in range(max(1, iterations)):
        spin = np.einsum('erbi,er->ebi', angular_response, torque.reshape(free.shape))
        if iterations:
            bias = free + np.einsum('erbi,ebi->er', rows[..., :3], spin)
            point, _, _, _ = pgs_contact_sweep(matrix, bias.reshape(point.shape), friction[..., 0], point, live, 1)
        wrench = np.einsum('erbi,er->ebi', rows, point.reshape(free.shape))
        velocity = cvel.copy()
        velocity[..., :3] += spin + np.einsum('ebij,ebj->ebi', inv_inertia, wrench[..., :3])
        velocity[..., 3:] += inv_mass[..., None] * wrench[..., 3:]
        if iterations:
            torque, _, velocity = pgs_angular_friction(velocity, inv_inertia, body_id, frame, point[..., 0],
                                                       friction[..., 1:], torque, live)
        velocity[fixed] = cvel[fixed]
        if iterations:
            round_impulse[:, step, :, :3] = point
            round_impulse[:, step, :, 3:] = torque
            round_cvel[:, step] = velocity

    impulse = np.concatenate((point, torque), axis=-1)
    cache = ContactHistory(np.where(live, contact_id, 0), live,
                           np.where(live[..., None, None], frame, 0), impulse.copy())
    return RigidStep(source, impulse, velocity, cache, round_impulse, round_cvel)
