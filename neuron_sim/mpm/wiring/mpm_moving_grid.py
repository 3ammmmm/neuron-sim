"""Quadratic APIC on a grid that moves with a rigid frame as the whole step:
``Options(transfer=ops.Use('mpm_moving_grid', velocity=..., omega=...))``.

The grid has the shape and spacing of ``grid_position``; its node (0, 0, 0) sits at the added state
``frame_origin`` and its axes turn with ``frame_quat`` (initially the frame's ``grid_position``
origin and the identity, so the grid starts where ``grid_position`` puts it). The frame moves with
the constant ``velocity`` and angular velocity ``omega`` (world, (3,) shared or (nenv, 3)), as
``neuron_sim.mpm.wiring._transfers.frames`` says; a frame written with ``sim.solver('mpm').write``
between steps moves the grid there. The operator transfers the particles in the frame at the start
of the step with a 27-slot quadratic stencil (the model's ``mpm_nneighbor`` must be 27), fits their
velocity and affine velocity to the grid (no force, no gravity, no boundary plane), advances them in
the grid's axes and places them with the frame at the end of the step, which becomes
``frame_origin`` and ``frame_quat``. Committed as ``neuron_sim.mpm.wiring._transfers.commit``
says: the stencil, the grid fields (momentum and velocity relative to the moving nodes, in the
grid's axes), the world velocity, ``affine`` and positions; F is not advanced. ``grid_position`` is
not moved. The local fields and ``status`` are not kept.
"""

from neuron_sim import ops
from neuron_sim.mpm.wiring import _transfers

__all__ = ['CONSTANTS', 'NEIGHBORS', 'OPTIONAL', 'READS', 'WHOLE', 'run']

CONSTANTS = ('velocity', 'omega')
OPTIONAL = {}
READS = ()
WHOLE = True
NEIGHBORS = 27

_FIELDS = ('node_index', 'neighbor_valid', 'weight', 'updated', 'grid_mass', 'grid_momentum', 'grid_velocity',
           'particle_velocity_new', 'particle_affine_new', 'particle_position')


def run(step, velocity, omega):
    """Return the frame at the end of the step."""
    frame = step.frame
    transfer = ops.reference('mpm_moving_grid')
    start, stop = _transfers.frames(step, velocity, omega)

    def call(row, rows):
        _, spacing, shape = _transfers.geometry(step, row)
        return transfer(frame.particle_position[rows], frame.particle_mass[rows], frame.particle_velocity[rows],
                        frame.affine[rows], frame.particle_valid[rows], type(start)(*(value[rows] for value in start)),
                        type(stop)(*(value[rows] for value in stop)), spacing, shape, step.dt)

    result = _transfers.per_environment(step, call, _FIELDS)
    return _transfers.commit(step, result, result['updated'], affine=result['particle_affine_new'],
                             frame_origin=stop.origin, frame_quat=stop.quat)
