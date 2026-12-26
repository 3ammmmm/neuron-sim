"""One quadratic PIC, deforming cloth and moving-body attachment substep."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.loads.cloth_attachment.reference import ClothAttachment
from neuron_sim.cloth.core.cloth_node_step.reference import ClothNodeStep
from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling.reference import cloth_rigid_coupling
from neuron_sim.constraint.maximal.maximal_free_motion.reference import FreeMotionResult
from neuron_sim.coupling.deformable.mpm_cloth_exchange.reference import Exchange, mpm_cloth_exchange
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection


class MpmClothBody(NamedTuple):
    exchange: Exchange
    target_position: np.ndarray
    target_velocity: np.ndarray
    attachment: ClothAttachment
    body_impulse: np.ndarray
    angular_impulse: np.ndarray
    particle_position: np.ndarray
    particle_velocity: np.ndarray
    cloth: ClothNodeStep
    rigid: FreeMotionResult


def run(position, mass, velocity, valid, origin, spacing, grid_shape,
        cloth_position, cloth_velocity, cloth_mass, face, sample_face, barycentric, friction,
        xpos, xquat, body_velocity, omega, body_mass, inertia, bindings, weights, local_offset,
        stiffness, damping, dt, *, normal_limit=np.inf, fixed=False, body_fixed=False, active=True):
    """Advance all three states from a common step-start snapshot.

    Particle and sample inputs follow mpm_cloth_exchange. Bindings are
    (vertex0, vertex1, vertex2, body), with local COM offsets and an active
    mask as in cloth_rigid_coupling. dt is positive, scalar or (env,).

    Sequential samples see earlier impulses, but exchange.cloth_velocity
    is provisional. Attachments use initial speeds. Commit their forces
    plus the accumulated node impulse / dt to the original cloth once.
    Body impulses include fixed supports; moments are about initial COMs.
    Only the post-exchange PIC velocity drives particle advection.
    """
    dtype = position.dtype
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(position),))
    if not np.all(np.isfinite(step) & (step > 0)):
        raise ValueError('expected positive finite dt')
    if len(cloth_position) != len(position) or cloth_velocity.shape != cloth_position.shape:
        raise ValueError('expected matching cloth states and environment count')
    if cloth_position.dtype != dtype or cloth_velocity.dtype != dtype:
        raise ValueError('cloth and particles must share environment count and precision')
    shape = cloth_position.shape[:2]
    fixed = np.broadcast_to(fixed, shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected a boolean fixed mask')
    cloth_mass = np.broadcast_to(np.asarray(cloth_mass, dtype=dtype), shape)
    exchange = mpm_cloth_exchange(
        position, mass, velocity, valid, origin, spacing, grid_shape, cloth_position, cloth_velocity,
        cloth_mass, fixed, face, sample_face, barycentric, friction, normal_limit,
    )
    duration = step[:, None, None]
    coupled = cloth_rigid_coupling(
        cloth_position, cloth_velocity, cloth_mass, xpos, xquat, body_velocity, omega, body_mass, inertia,
        bindings, weights, local_offset, stiffness, damping, step, active=active, fixed=fixed,
        body_fixed=body_fixed, external_force=exchange.node_impulse / duration,
    )
    advanced = mpm_particle_advection(position, exchange.particle_velocity, step, valid & (mass > 0))
    loads = coupled.attachment
    return MpmClothBody(
        exchange, coupled.target_position, coupled.target_velocity, loads,
        duration * loads.anchor_force, duration * loads.anchor_torque,
        advanced, exchange.particle_velocity, coupled.cloth, coupled.rigid,
    )
