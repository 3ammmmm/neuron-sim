"""Boundary tables for the attached MPM grid: ``sim.tool('scene_mpm_boundary', regions=..., ...)``.

``regions`` are ``scene_mpm_boundary.Region`` declarations (a face, a kind, node spans, a motion
name, a material mask, a priority, a friction); ``motions`` names constant wall velocities;
``nmaterial`` is the number of materials the masks refer to (1 when omitted). The grid shape is the
attached frame's (``mpm_grid_shape``). The result is the static table of the nodes each region owns,
the regions active at each (node, material) and the overlaps, and the periodic axes.
"""

from neuron_sim.mpm.core import mpm_step_state
from neuron_sim.mpm.core.scene_mpm_boundary import load_mpm_boundary

__all__ = ['run']


def run(sim, regions, motions=None, nmaterial=1):
    """Return the ``BoundaryIndex`` of ``regions`` on the attached grid."""
    sim.solver('mpm')
    grid_shape = mpm_step_state.build(sim._model, sim._data.nenv, sim._data.dtype).dimensions.grid_shape
    return load_mpm_boundary(grid_shape, nmaterial, regions, motions)
