"""Pack decoded SPH points without deriving physical properties from display widths."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_scene_layout",
    summary="Pack decoded SPH points into a fluid prefix and boundary suffix with batched particle data.",
    reference=(),
    kernel=(),
    static=(),
    host=("SphSceneLayout", "SphSceneData", "load_sph_scene"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True, eq=False)
class SphSceneLayout:
    """Fluid prefix and boundary suffix, each in source order.

    source_index[slot] identifies the input row; slot_index[row] is its inverse.
    All other arrays are indexed by packed slot, without an environment axis.
    """

    nfluid: int
    source_index: np.ndarray
    slot_index: np.ndarray
    particle_id: np.ndarray
    material_id: np.ndarray
    wall_id: np.ndarray
    mass: np.ndarray
    smoothing_length: np.ndarray


@dataclass(eq=False)
class SphSceneData:
    """Independent environments, with particle slots on axis 1."""

    pos: np.ndarray
    vel: np.ndarray
    valid: np.ndarray
    smoothing_length: np.ndarray
    density: np.ndarray
    pressure: np.ndarray


def load_sph_scene(points, *, particle_id, material_id, wall_id, mass, smoothing_length, velocities=None, nenv=1):
    """Return (layout, data) for finite float32/64 points (N,3) in world space.

    Supply unique int64 particle IDs and a wall ID per point (-1 for fluid,
    otherwise a nonnegative wall index). Nonnegative material IDs, positive
    mass and support length may be scalar or per point. Boundary masses are
    effective sample masses. Velocity defaults to rest; density and pressure
    start at zero until evaluated by the solver.
    """
    if not isinstance(nenv, (int, np.integer)) or isinstance(nenv, bool) or nenv < 1:
        raise ValueError('nenv must be a positive integer')
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3 or points.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 points (N,3)')
    if not np.isfinite(points).all():
        raise ValueError('points must be finite')
    count = len(points)

    def ids(name, value, minimum, scalar=False):
        array = np.asarray(value)
        if array.shape != (count,) and not (scalar and array.ndim == 0):
            raise ValueError(f'invalid {name} shape')
        if array.dtype.kind not in 'iu' or np.any(array < minimum) or np.any(array > np.iinfo(np.int64).max):
            raise ValueError(f'invalid {name} integer ID')
        return np.broadcast_to(array.astype(np.int64, copy=False), (count,))

    def real(name, value):
        array = np.asarray(value)
        if array.dtype.kind not in 'iuf':
            raise ValueError(f'{name} must be real')
        with np.errstate(over='ignore', under='ignore'):
            array = array.astype(points.dtype, copy=False)
        if not np.isfinite(array).all():
            raise ValueError(f'{name} must be finite in point precision')
        return array

    def positive(name, value):
        array = real(name, value)
        if array.shape not in ((), (count,)) or np.any(array <= 0):
            raise ValueError(f'expected positive scalar or per-point {name}')
        return np.broadcast_to(array, (count,))

    particle_id = ids('particle_id', particle_id, np.iinfo(np.int64).min)
    if np.unique(particle_id).size != count:
        raise ValueError('particle_id must be unique')
    material_id = ids('material_id', material_id, 0, scalar=True)
    wall_id = ids('wall_id', wall_id, -1)
    mass = positive('mass', mass)
    smoothing_length = positive('smoothing_length', smoothing_length)
    velocities = np.zeros_like(points) if velocities is None else real('velocities', velocities)
    if velocities.shape != points.shape:
        raise ValueError('expected velocities (N,3)')

    fluid = np.flatnonzero(wall_id == -1)
    order = np.concatenate((fluid, np.flatnonzero(wall_id >= 0)))
    inverse = np.empty_like(order)
    inverse[order] = np.arange(count)
    layout = SphSceneLayout(
        len(fluid), order, inverse, particle_id[order], material_id[order], wall_id[order],
        mass[order], smoothing_length[order],
    )
    for field in vars(layout).values():
        if isinstance(field, np.ndarray):
            field.flags.writeable = False

    def batch(array):
        return np.broadcast_to(array, (nenv, *array.shape)).copy()

    shape = (nenv, count)
    data = SphSceneData(
        batch(points[order]), batch(velocities[order]), np.ones(shape, dtype=bool),
        batch(layout.smoothing_length), np.zeros(shape, points.dtype), np.zeros(shape, points.dtype),
    )
    return layout, data
