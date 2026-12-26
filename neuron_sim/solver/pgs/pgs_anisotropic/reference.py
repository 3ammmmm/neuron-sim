"""Fixed-round point contacts with material-aligned sliding friction."""

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.solver.pgs.pgs_body_response.reference import pgs_body_response
from neuron_sim.solver.pgs.pgs_rigid_step.reference import ContactHistory, RigidStep


def _material_frame(normal, material):
    unit, length = _math.normalize_with_norm(normal)
    cross = np.cross(unit, material)
    transverse, size = _math.normalize_with_norm(cross)
    fallback, _ = _math.orthogonals(unit)
    cutoff = np.maximum(1e-15, 16 * np.finfo(unit.dtype).eps * _math.norm(material))
    tangent = np.where((size > cutoff)[..., None], np.cross(transverse, unit), fallback)
    return np.stack((unit, tangent, np.cross(unit, tangent)), axis=-2), length >= 1e-15


def _ellipse(trial, load, friction):
    radius = load[..., None] * friction
    enabled = radius > 0
    scaled = np.divide(trial, radius, out=np.zeros_like(trial), where=enabled)
    length = np.hypot(scaled[..., 0], scaled[..., 1])
    return np.where(enabled, trial, 0) / np.maximum(1, length)[..., None]


def _seed(history, contact_id, live, frame, friction):
    source = np.full(live.shape, -1, dtype=np.intp)
    impulse = np.zeros_like(frame[..., 0])
    if history is None or not history.valid.shape[1]:
        return source, impulse

    available = history.valid.copy()
    for slot in range(live.shape[1]):
        match = available & live[:, slot, None] & (history.contact_id == contact_id[:, slot, None])
        source[:, slot] = np.where(match.any(axis=1), match.argmax(axis=1), -1)
        available &= ~match
    env, slot = np.nonzero(source >= 0)
    old = (env, source[env, slot])
    world = np.einsum('ni,nij->nj', history.impulse[old], history.frame[old])
    local = np.einsum('nij,nj->ni', frame[env, slot], world)
    local[:, 0] = np.maximum(local[:, 0], 0)
    local[:, 1:] = _ellipse(local[:, 1:], local[:, 0], friction[env, slot])
    impulse[env, slot] = local
    return source, impulse


def pgs_anisotropic(cvel, inv_mass, inv_inertia, body_id, arm, normal, material, contact_id, valid,
                    friction, iterations, history=None):
    """Solve supplied contacts from free velocities; return a three-row RigidStep.

    World cvel (E,B,6; angular then COM linear), inv_mass (E,B), inv_inertia
    (E,B,3,3), distinct body_id pairs (E,C,2) and COM arms (E,C,2,3) follow
    pgs_body_response. Positive impulses act on the second endpoint. World
    normal and material (E,C,3) define rows n, projected material t, n x t.
    A missing material direction uses orthogonals(n); tiny normals retire.
    Nonnegative friction (E,C,2) gives coefficients along the two tangents.
    All floats share precision. IDs and valid masks are (E,C).

    Pass the previous result's history only. First responding ID matches
    transfer world impulses, even for zero rounds. Each round (axis 1 of
    snapshots) scans slots in order, committing the normal before the two
    simultaneous diagonal tangent trials and their joint radial projection.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    nenv, ncon = valid.shape
    frame, oriented = _material_frame(np.where(valid[..., None], normal, 0), np.where(valid[..., None], material, 0))
    active = valid & oriented
    jac, _, matrix = pgs_body_response(body_id, frame, arm, active, cvel, inv_mass, inv_inertia)
    diagonal = matrix.diagonal(axis1=1, axis2=2).reshape(nenv, ncon, 3)
    live = active & (diagonal > 0).all(axis=-1)
    diagonal = np.where(live[..., None], diagonal, 1)
    friction = np.where(live[..., None], friction, 0)
    frame = np.where(live[..., None, None], frame, 0)
    source, impulse = _seed(history, contact_id, live, frame, friction)

    rows = jac.reshape(nenv, ncon, 3, *cvel.shape[1:])
    response = np.empty_like(rows)
    response[..., :3] = np.einsum('ebij,ecrbj->ecrbi', inv_inertia, rows[..., :3])
    response[..., 3:] = inv_mass[:, None, None, :, None] * rows[..., 3:]
    velocity = cvel + np.einsum('ecrbi,ecr->ebi', response, impulse)
    fixed = (inv_mass == 0) & ~inv_inertia.any(axis=(-2, -1))
    velocity[fixed] = cvel[fixed]
    round_impulse = np.empty((nenv, iterations, ncon, 3), dtype=cvel.dtype)
    round_cvel = np.empty((nenv, iterations, *cvel.shape[1:]), dtype=cvel.dtype)
    for step in range(iterations):
        for slot in range(ncon):
            current = impulse[:, slot]
            speed = np.einsum('ebi,ebi->e', rows[:, slot, 0], velocity)
            load = np.where(live[:, slot], np.maximum(current[:, 0] - speed / diagonal[:, slot, 0], 0), 0)
            velocity += response[:, slot, 0] * (load - current[:, 0])[:, None, None]
            current[:, 0] = load
            slip = np.einsum('erbi,ebi->er', rows[:, slot, 1:], velocity)
            pair = _ellipse(current[:, 1:] - slip / diagonal[:, slot, 1:], load, friction[:, slot])
            velocity += np.einsum('erbi,er->ebi', response[:, slot, 1:], pair - current[:, 1:])
            current[:, 1:] = pair
        velocity[fixed] = cvel[fixed]
        round_impulse[:, step] = impulse
        round_cvel[:, step] = velocity
    cache = ContactHistory(np.where(live, contact_id, 0), live, frame, impulse.copy())
    return RigidStep(source, impulse, velocity, cache, round_impulse, round_cvel)
