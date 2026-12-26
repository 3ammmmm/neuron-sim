"""Conversions shared by the MPM heat terms that run after the advance."""

import numpy as np

from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.mpm.wiring.advance import environment_table

__all__ = ['geometry', 'grid', 'path', 'per_particle', 'schedule']


def grid(sim, dtype):
    """``(dt, grid_shape)`` of the attached MPM frame: the model timestep in ``dtype`` and the node counts."""
    dimensions = batch.dimensions(sim._model)
    return np.dtype(dtype).type(sim._model.opt.timestep), np.asarray(dimensions.grid_shape, np.int64)


def per_particle(value, like):
    """``value`` broadcast to the (env, particle) shape and the dtype of ``like``, as a new array."""
    return np.ascontiguousarray(np.broadcast_to(np.asarray(value, like.dtype), like.shape))


def schedule(dt, substeps):
    """``substeps`` equal thermal substeps that together last the model timestep ``dt``."""
    count = int(substeps)
    return np.full(count, dt / count if count > 0 else 0, dtype=np.asarray(dt).dtype)


def path(start, velocity, time, dt, nenv, dtype):
    """``(begin, end)`` of each source over the step just taken, (nenv, source, 3).

    A source sits at ``start + velocity * t``; ``time`` is the simulation time at the end of the
    step. ``start`` and ``velocity`` are (source, 3) shared by every environment or (nenv, source, 3).
    """
    start = environment_table(start, nenv, dtype, 3)
    velocity = environment_table(velocity, nenv, dtype, 3)
    stop = np.broadcast_to(np.asarray(time, dtype), (nenv,))[:, None, None]
    return start + velocity * (stop - dt), start + velocity * stop


def geometry(grid_position, grid_shape, row):
    """``(origin, spacing)`` of the grid of environment ``row``, from node (0, 0, 0) and its axis neighbours."""
    nodes = grid_position[row].reshape(*(int(size) for size in grid_shape), 3)
    origin = nodes[0, 0, 0]
    spacing = np.array([nodes[1, 0, 0, 0], nodes[0, 1, 0, 1], nodes[0, 0, 1, 2]], dtype=grid_position.dtype) - origin
    return origin, spacing
