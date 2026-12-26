"""Affine (APIC) particle-grid transfer: ``Options(transfer='mpm_affine_transfer')``.

It keeps the stages of the advance and replaces two transfers. After the deposit, the grid mass and
momentum come from the operator's ``particle_to_grid``, which carries each particle's affine velocity
(the frame's ``affine``, at the start of the step) to the nodes of its trilinear stencil; the stress,
the grid solve and the boundary then run on them. At the gather, the operator's ``grid_to_particle``
fits each active particle's velocity and affine velocity to the final grid velocity (nodes with
positive mass); the velocity is advected and committed as ``particle_velocity_new`` and
``particle_velocity``, the affine velocity is committed as ``affine``. The trilinear stencil of the
step (``node_index``, ``weight``, ``weight_gradient``) and the gradient stage are unchanged. Grid
geometry is read from ``grid_position`` per environment.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ()
OPTIONAL = {}
READS = ()


def _geometry(step, row):
    shape = np.asarray(step.layout.grid_shape)
    return (*_thermal.geometry(step.frame.grid_position, shape, row), shape)


def run(step):
    frame = step.frame
    scatter = ops.reference('mpm_affine_transfer', 'particle_to_grid')
    mass, momentum = np.zeros_like(frame.grid_mass), np.zeros_like(frame.grid_momentum)
    for row in range(len(mass)):
        rows = slice(row, row + 1)
        grid_mass, grid_momentum = scatter(
            frame.particle_position[rows], frame.particle_mass[rows], frame.particle_velocity[rows],
            frame.affine[rows], step.active[rows], *_geometry(step, row))
        mass[row], momentum[row] = grid_mass[0], grid_momentum[0]
    step.set(grid_mass=mass, grid_momentum=momentum)
    step.gather = _gather


def _gather(step):
    """Particle velocity (returned) and affine velocity (written to ``affine``) from the final grid velocity."""
    frame = step.frame
    fit = ops.reference('mpm_affine_transfer', 'grid_to_particle')
    velocity, affine = np.zeros_like(frame.particle_velocity), np.zeros_like(frame.affine)
    for row in range(len(velocity)):
        rows = slice(row, row + 1)
        recovered, slope = fit(frame.particle_position[rows], frame.grid_mass[rows], step.velocity[rows],
                               step.active[rows], *_geometry(step, row))
        velocity[row], affine[row] = recovered[0], slope[0]
    step.set(affine=np.where(step.active[..., None, None], affine, frame.affine))
    return velocity
