"""Finite particle domains on a grid that moves with a rigid frame as the whole step:
``Options(transfer=ops.Use('mpm_moving_domain', velocity=..., omega=...))``.

The grid and its frame are those of ``mpm_moving_grid`` (added state ``frame_origin`` and
``frame_quat``, constant ``velocity`` and ``omega``, see ``neuron_sim.mpm.wiring._transfers.frames``).
Each particle is the box x + H s, s in [-1, 1]^3, with H the added field ``half_axes`` (physical
half-axis columns; zero until given with ``Options(added=...)``, and a zero box has no support).
The operator averages the hat functions and their derivatives over the part of each box inside the
grid (the model's ``mpm_nneighbor`` is the slot count; it refuses a box that touches more nodes),
scatters mass and affine momentum (``affine``), samples the grid velocity and its gradient (no
force, no gravity, no boundary plane), advances the particles in the grid's axes and places them
with the frame at the end of the step, which becomes ``frame_origin`` and ``frame_quat``. Committed
as ``neuron_sim.mpm.wiring._transfers.commit`` says: the stencil, the grid fields (momentum and
velocity relative to the moving nodes, in the grid's axes), the world velocity, ``affine`` and
positions; F and H are not advanced. ``grid_position`` is not moved. The weight gradients (in the
grid's axes) and the local fields are not kept.
"""

from neuron_sim import ops
from neuron_sim.mpm.wiring import _transfers

__all__ = ['CONSTANTS', 'NEIGHBORS', 'OPTIONAL', 'READS', 'WHOLE', 'run']

CONSTANTS = ('velocity', 'omega')
OPTIONAL = {}
READS = ()
WHOLE = True
NEIGHBORS = None

_FIELDS = ('node_index', 'neighbor_valid', 'weight', 'updated', 'grid_mass', 'grid_momentum', 'grid_velocity',
           'particle_velocity_new', 'particle_affine_new', 'particle_position')


def run(step, velocity, omega):
    """Return the frame at the end of the step."""
    frame = step.frame
    transfer = ops.reference('mpm_moving_domain')
    start, stop = _transfers.frames(step, velocity, omega)
    nneighbor = frame.node_index.shape[-1]

    def call(row, rows):
        _, spacing, shape = _transfers.geometry(step, row)
        return transfer(frame.particle_position[rows], frame.half_axes[rows], frame.particle_mass[rows],
                        frame.particle_velocity[rows], frame.affine[rows], frame.particle_valid[rows],
                        type(start)(*(value[rows] for value in start)), type(stop)(*(value[rows] for value in stop)),
                        spacing, shape, step.dt, nneighbor=nneighbor)

    result = _transfers.per_environment(step, call, _FIELDS)
    return _transfers.commit(step, result, result['updated'], affine=result['particle_affine_new'],
                             frame_origin=stop.origin, frame_quat=stop.quat)
