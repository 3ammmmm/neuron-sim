"""Elastic PIC advance on the base MPM step ports."""

from dataclasses import replace

import numpy as np

from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.mpm.core.mpm_batch_state import reference as mpm_batch_state
from neuron_sim.mpm.core.mpm_deformation_update.reference import mpm_deformation_update
from neuron_sim.mpm.core.mpm_fiber_step_entry.reference import _deposit
from neuron_sim.mpm.domain.mpm_grid_boundary.reference import mpm_grid_boundary
from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.reference import mpm_grid_update
from neuron_sim.mpm.core.mpm_grid_update.static import mass_floor
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection
from neuron_sim.mpm.material.mpm_stress_scatter.reference import mpm_stress_scatter

BINDING = replace(state.BINDING, segment='mpm_step_entry')


def run(model, data):
    layout = state.build(model, data.nenv, data.dtype)
    if layout.materials is not None:
        raise NotImplementedError('mpm_step_entry static binding does not expose fiber ports')
    plan = mpm_batch_state.build(model, data.nenv, data.dtype)
    if plan.nparticle and plan.nneighbor != 8:
        raise ValueError('trilinear PIC requires eight neighbors')
    frame = plan._exchange(data)
    if not plan.nparticle:
        return frame

    active = _deposit(plan, frame)
    piola, tau, slots, force, material_valid = mpm_stress_scatter(
        frame.deformation_gradient, frame.reference_volume, frame.lame_lambda, frame.shear_modulus,
        frame.node_index, frame.weight_gradient, active, frame.neighbor_valid, plan.nnode)
    dt = plan.dtype.type(model.opt.timestep)
    gravity = np.asarray(model.opt.gravity, dtype=plan.dtype)
    free = mpm_grid_update(frame.grid_mass, frame.grid_momentum, force + frame.external_force, gravity, dt,
                           mass_floor(model))
    velocity = free.copy()
    if plan.nplane:
        _, velocity, impulse, reaction = mpm_grid_boundary(
            frame.grid_position, frame.grid_mass, frame.grid_mass[..., None] * free,
            frame.point, frame.normal, frame.wall_velocity, frame.distance, frame.friction, frame.enabled)
        frame = frame.replace(impulse=impulse, reaction=reaction)

    recovered = mpm_grid_to_particle(velocity, frame.node_index, frame.weight, active, frame.neighbor_valid)
    position = mpm_particle_advection(frame.particle_position, recovered, dt, active)
    rate, updated, ratio, valid, flipped = mpm_deformation_update(
        velocity, frame.node_index, frame.weight_gradient, frame.deformation_gradient, dt, active, frame.neighbor_valid)
    return frame.replace(
        piola=piola, tau=tau, slot_force=slots, grid_force=force, material_valid=material_valid,
        free_velocity=free, grid_velocity=velocity, particle_velocity_new=recovered, particle_position=position,
        particle_velocity=np.where(active[..., None], recovered, frame.particle_velocity),
        velocity_gradient=rate, deformation_gradient=updated, volume_ratio=ratio,
        volume=frame.reference_volume * ratio, deformation_valid=valid, flipped=flipped)
