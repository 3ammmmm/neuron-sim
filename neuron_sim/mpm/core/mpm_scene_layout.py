"""Pack one decoded point set into independent MPM batch rows."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.mpm.core.mpm_batch_state.reference import BatchLayout
from neuron_sim.types import Data

OPERATOR = Operator(
    name="mpm_scene_layout",
    summary="Pack one decoded point set into independent MPM batch rows sorted by material and particle id.",
    reference=(),
    kernel=(),
    static=(),
    host=("MpmScene", "load_mpm_scene"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class MpmScene:
    """Shared slot metadata and grid geometry, plus environment-first batch state.

    Slots for material_ids[i] span offsets[i]:offsets[i+1]. material is the
    dense phase index for each batch slot; -1 marks padding, as in particle_id.
    The closed node box is [origin, upper], with z varying fastest.
    """

    plan: BatchLayout
    data: Data
    particle_id: np.ndarray
    material_ids: np.ndarray
    offsets: np.ndarray
    material: np.ndarray
    density: np.ndarray
    origin: np.ndarray
    spacing: np.ndarray
    upper: np.ndarray
    supplied_history: frozenset[str]


def _ids(name, values, count):
    array = np.asarray(values)
    if not count and array.shape == (0,):
        return np.empty(0, dtype=np.int64)
    if (array.shape != (count,) or array.dtype.kind not in 'iu'
            or np.any(array < 0) or np.any(array > np.iinfo(np.int64).max)):
        raise ValueError(f'{name} must contain one nonnegative int64 ID per point')
    return array.astype(np.int64)


def _real(name, values, shape, dtype, *, positive=False):
    array = np.asarray(values)
    if array.dtype.kind not in 'iuf' or array.shape != shape:
        raise ValueError(f'{name} must be real with shape {shape}')
    with np.errstate(over='ignore'):
        array = array.astype(dtype)
    if not np.isfinite(array).all() or (positive and np.any(array <= 0)):
        raise ValueError(f'invalid {name}')
    return array


def load_mpm_scene(points, *, particle_id, material, mass, density, origin, spacing, grid_shape,
                   capacity=None, nenv=1, dtype=np.float64, **history):
    """Sort by (material, particle_id), preserving all point-aligned inputs.

    points is (N, 3); IDs, mass and density are required (N,) columns.
    Optional history columns use the batch state names and omit the environment axis:
    particle_velocity, deformation_gradient, affine, volume_ratio, plastic_ratio.
    Only absent fields take batch defaults. No constitutive law is inferred.
    """
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('points must have shape (N, 3)')
    count = len(points)
    plan = BatchLayout(nenv, count if capacity is None else capacity, grid_shape, 27, dtype)
    if plan.nparticle < count:
        raise ValueError('capacity smaller than point count')
    dtype = plan.dtype
    origin = _real('origin', origin, (3,), dtype)
    spacing = _real('spacing', spacing, () if np.ndim(spacing) == 0 else (3,), dtype, positive=True)
    spacing = np.broadcast_to(spacing, (3,))
    with np.errstate(over='ignore'):
        upper = origin + (np.asarray(plan.grid_shape) - 1).astype(dtype) * spacing
    if not np.isfinite(upper).all() or np.any(upper <= origin):
        raise ValueError('invalid grid extent')
    points = _real('points', points, (count, 3), dtype)
    if np.any(points < origin) or np.any(points > upper):
        raise ValueError('points outside grid')

    ids = _ids('particle_id', particle_id, count)
    if np.unique(ids).size != count:
        raise ValueError('duplicate particle_id')
    materials = _ids('material', material, count)
    order = np.lexsort((ids, materials))
    material_ids, phases, sizes = np.unique(materials, return_inverse=True, return_counts=True)
    offsets = np.concatenate(([0], sizes.cumsum()))
    mass = _real('mass', mass, (count,), dtype, positive=True)
    density = _real('density', density, (count,), dtype, positive=True)
    with np.errstate(over='ignore', under='ignore'):
        volume = mass / density
    if not np.isfinite(volume).all() or np.any(volume <= 0):
        raise ValueError('invalid reference_volume')

    def slots(column, fill=0):
        result = np.full((plan.nparticle, *column.shape[1:]), fill, dtype=column.dtype)
        result[:count] = column[order]
        return result

    def batch(column):
        return np.broadcast_to(column, (plan.nenv, *column.shape))

    values = {
        'particle_valid': batch(np.arange(plan.nparticle) < count),
        'particle_position': batch(slots(points)),
        'particle_mass': batch(slots(mass)),
        'reference_volume': batch(slots(volume)),
    }
    for name, column in history.items():
        if name not in ('particle_velocity', 'deformation_gradient', 'affine', 'volume_ratio', 'plastic_ratio'):
            raise TypeError(f'unknown particle history: {name}')
        shape = (count, *plan.exchange[name].shape[2:])
        ratio = name in ('volume_ratio', 'plastic_ratio')
        packed = slots(_real(name, column, shape, dtype, positive=ratio), fill=int(ratio))
        if name == 'deformation_gradient':
            packed[count:] = np.eye(3, dtype=dtype)
        values[name] = batch(packed)

    nodes = np.indices(plan.grid_shape, dtype=dtype).reshape(3, -1).T
    values['grid_position'] = batch(origin + nodes * spacing)
    return MpmScene(plan, plan.load(values), slots(ids, -1), material_ids, offsets,
                    batch(slots(phases.astype(np.int32), -1)), slots(density), origin, spacing, upper,
                    frozenset(history))
