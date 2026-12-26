"""One trilinear PIC advance in the topology owner's current slot order."""

import numpy as np

from neuron_sim.mpm.core.mpm_fiber_step_entry.static import BINDING as BINDING
from neuron_sim.mpm.core.mpm_fiber_step_entry.static import FIELDS as FIELDS
from neuron_sim.mpm.core.mpm_fiber_batch import reference as mpm_fiber_batch
from neuron_sim.mpm.core import mpm_particle_grid
from neuron_sim.mpm.core.mpm_deformation_update.reference import mpm_deformation_update
from neuron_sim.mpm.material.mpm_elastic_step.reference import _stencil
from neuron_sim.mpm.domain.mpm_grid_boundary.reference import mpm_grid_boundary
from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.reference import mpm_grid_update
from neuron_sim.mpm.core.mpm_grid_update.static import mass_floor
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection


def _deposit(plan, frame):
    active = np.empty_like(frame.particle_valid)
    for row in range(plan.nenv):
        nodes = frame.grid_position[row].reshape(plan.logical['grid_position'].shape)
        origin = nodes[0, 0, 0]
        spacing = np.array([nodes[1, 0, 0, 0], nodes[0, 1, 0, 1], nodes[0, 0, 1, 2]]) - origin
        geometry = origin, spacing, plan.grid_shape
        batch = slice(row, row + 1)
        mass, momentum = mpm_particle_grid.run(
            frame.particle_position[batch], frame.particle_mass[batch], frame.particle_velocity[batch],
            frame.particle_valid[batch], *geometry)
        frame.grid_mass[row] = mass.reshape(plan.nnode)
        frame.grid_momentum[row] = momentum.reshape(plan.nnode, 3)
        mask, index, weight, gradient = _stencil(
            frame.particle_position[row], frame.particle_valid[row], *geometry)
        active[row] = mask
        frame.node_index[row] = index
        frame.neighbor_valid[row] = mask[:, None]
        frame.weight[row] = weight
        frame.weight_gradient[row] = gradient
    return active


def run(model, data):
    plan = mpm_fiber_batch.build(model, data.nenv, data.dtype)
    if plan.nparticle and plan.nneighbor != 8:
        raise ValueError('trilinear PIC requires eight neighbors')
    frame = plan._exchange(data.replace(neighbor_valid=np.zeros_like(data.neighbor_valid)))
    if not plan.nparticle:
        return frame

    active = _deposit(plan, frame)
    local = frame.replace(particle_valid=active, group_id=np.where(active[..., None], frame.group_id, -1),
                          material_slot=np.where(active[..., None], frame.material_slot, -1))
    response = plan.response(local)
    dt = plan.dtype.type(model.opt.timestep)
    gravity = np.asarray(model.opt.gravity, dtype=plan.dtype)
    free = mpm_grid_update(frame.grid_mass, frame.grid_momentum, response.grid_force + frame.external_force,
                           gravity, dt, mass_floor(model))
    if plan.nplane:
        _, velocity, impulse, reaction = mpm_grid_boundary(
            frame.grid_position, frame.grid_mass, frame.grid_mass[..., None] * free,
            frame.point, frame.normal, frame.wall_velocity, frame.distance, frame.friction, frame.enabled)
        frame = frame.replace(impulse=impulse, reaction=reaction)
    else:
        velocity = free.copy()

    recovered = mpm_grid_to_particle(velocity, frame.node_index, frame.weight, active, frame.neighbor_valid)
    position = mpm_particle_advection(frame.particle_position, recovered, dt, active)
    rate, updated, ratio, valid, flipped = mpm_deformation_update(
        velocity, frame.node_index, frame.weight_gradient, frame.deformation_gradient, dt, active, frame.neighbor_valid)
    return frame.replace(
        current_direction=response.current_direction, stretch=response.stretch, fiber_energy=response.fiber_energy,
        piola=response.first_piola, tau=response.kirchhoff, slot_force=response.slot_force,
        grid_force=response.grid_force, material_valid=response.valid, free_velocity=free, grid_velocity=velocity,
        particle_velocity_new=recovered, particle_position=position,
        particle_velocity=np.where(active[..., None], recovered, frame.particle_velocity),
        velocity_gradient=rate, deformation_gradient=updated, volume_ratio=ratio,
        volume=frame.reference_volume * ratio, deformation_valid=valid, flipped=flipped)
