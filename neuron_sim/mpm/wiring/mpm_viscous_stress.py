"""Newtonian viscosity as a grid velocity term: ``Options(velocity_terms=('mpm_viscous_stress',))``.

It runs after the grid solve and the boundary, before the gather. The velocity gradient is taken
from that grid velocity on this step's stencil; the shear viscosity is the frame's ``viscosity``, the
bulk viscosity the constant ``bulk_viscosity`` (scalar or (nenv, nparticle), default 0), the volume
V0 J with the J at the start of the step. The viscous force is then applied over the step to the
grid velocity (``mpm_grid_update`` with that force alone, no gravity) and, when the model has
boundary planes, ``mpm_grid_boundary`` projects the velocity again; its impulse and reaction are
added to ``impulse`` and ``reaction``. The viscous force is added to ``grid_force`` and the viscous
stress to ``stress``.
"""

import numpy as np

from neuron_sim import ops

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ()
OPTIONAL = {'bulk_viscosity': 0}
READS = ()


def run(step, bulk_viscosity=0):
    frame = step.frame
    result = ops.reference('mpm_viscous_stress')(
        step.velocity, frame.node_index, frame.weight_gradient, frame.reference_volume * frame.volume_ratio,
        frame.viscosity, bulk_viscosity, step.active, frame.neighbor_valid)
    step.force = step.force + result.grid_force
    step.add(stress=result.stress)
    velocity = ops.reference('mpm_grid_update')(
        frame.grid_mass, frame.grid_mass[..., None] * step.velocity, result.grid_force,
        np.zeros_like(step.gravity), step.dt)
    if step.layout.nplane:
        _, velocity, impulse, reaction = ops.reference('mpm_grid_boundary')(
            frame.grid_position, frame.grid_mass, frame.grid_mass[..., None] * velocity,
            frame.point, frame.normal, frame.wall_velocity, frame.distance, frame.friction, frame.enabled)
        step.add(impulse=impulse, reaction=reaction)
    step.velocity = velocity
