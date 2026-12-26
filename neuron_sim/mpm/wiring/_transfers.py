"""Layout conversions shared by the transfers that advance the whole MPM step in one call.

:func:`per_environment` calls an operator once per environment, with that environment's grid
geometry (origin and spacing from ``grid_position``, as the deposit of the elastic advance reads
them), and stacks the fields of its results. :func:`frames` gives the grid frame of the moving
transfers at the start and at the end of the step. :func:`commit` writes a transfer's result into the
frame at the end of the step: the stencil, the grid, the gathered velocity of the particles the
transfer updated and their positions. These transfers apply no force and no boundary plane; F,
``volume_ratio`` and ``plastic_ratio`` keep their values unless the glue gives them, ``grid_force``,
``impulse``, ``reaction`` and the stress scratch stay zero, ``free_velocity`` is the grid velocity
and ``volume`` is ``reference_volume * volume_ratio``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal
from neuron_sim.mpm.wiring.advance import environment_table
from neuron_sim.primitives.vector_math.reference import axis_angle_to_quat, normalize, normalize_with_norm, quat_mul

__all__ = ['commit', 'frames', 'geometry', 'per_environment']

_GRID = ('node_index', 'neighbor_valid', 'weight', 'grid_mass', 'grid_momentum', 'grid_velocity')


def geometry(step, row):
    """``(origin, spacing, grid_shape)`` of the grid of environment ``row``."""
    shape = np.asarray(step.layout.grid_shape)
    return (*_thermal.geometry(step.frame.grid_position, shape, row), shape)


def per_environment(step, call, names):
    """``{name: stacked field}`` of ``call(row, rows)`` for each environment ``row`` (``rows`` its slice)."""
    results = [call(row, slice(row, row + 1)) for row in range(len(step.frame.particle_valid))]
    return {name: np.concatenate([getattr(result, name) for result in results]) for name in names}


def commit(step, result, updated, **fields):
    """The frame at the end of the step from a transfer's ``result`` (frame field -> array).

    ``result`` holds the grid fields (``node_index``, ``neighbor_valid``, ``weight``, ``grid_mass``,
    ``grid_momentum``, ``grid_velocity``), ``particle_velocity_new`` and ``particle_position``;
    ``updated`` marks the particles whose velocity is replaced; ``fields`` are further frame fields
    (``affine``, ``weight_gradient``, added state, ...), which take precedence. Arrays are cast to
    the frame's dtypes.
    """
    frame = step.frame
    velocity = result['particle_velocity_new']
    values = {name: result[name] for name in _GRID}
    values.update(
        free_velocity=result['grid_velocity'], particle_velocity_new=velocity,
        particle_position=result['particle_position'],
        particle_velocity=np.where(updated[..., None], velocity, frame.particle_velocity),
        volume=frame.reference_volume * frame.volume_ratio)
    values.update(fields)
    for name, value in values.items():
        target = getattr(frame, name)
        value = np.asarray(value)
        if value.shape != target.shape:
            raise ValueError(f'{name}: the transfer gives shape {value.shape}, the frame holds {target.shape}')
        values[name] = value.astype(target.dtype, copy=False)
    return frame.replace(**values)


def frames(step, velocity, omega):
    """``(frame, frame_out)`` of the moving grid over the step, as the operators' ``Frame`` (nenv rows).

    The frame at the start of the step is the added state ``frame_origin`` (world position of grid
    node (0, 0, 0)) and ``frame_quat`` (local-to-world unit wxyz). It moves with the constant
    ``velocity`` and world angular velocity ``omega`` ((3,) shared or (nenv, 3)): over the timestep
    the origin moves by ``velocity * dt`` and the orientation turns by ``omega * dt`` about the
    world axes.
    """
    frame = step.frame
    nenv, dtype = len(frame.frame_origin), frame.frame_origin.dtype
    velocity = environment_table(velocity, nenv, dtype, 2)
    omega = environment_table(omega, nenv, dtype, 2)
    origin, quat = frame.frame_origin, normalize(frame.frame_quat)
    axis, speed = normalize_with_norm(omega)
    turn = axis_angle_to_quat(axis, step.dt * speed)
    shape = ops.reference('mpm_moving_grid', 'Frame')
    return (shape(origin, quat, velocity, omega),
            shape(origin + velocity * step.dt, normalize(quat_mul(turn, quat)), velocity, omega))
