"""Load explicit SPH wall samples in rigid-body coordinates."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="scene_sph_wall_samples",
    summary="Validated read-only SPH wall sample columns sorted by body and boundary ID.",
    reference=(),
    kernel=(),
    static=(),
    host=("SphWallSamples", "load_sph_wall_samples"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True, eq=False)
class SphWallSamples:
    """Read-only columns. Body k owns rows body_offset[k]:body_offset[k+1]."""

    body_offset: np.ndarray
    body_id: np.ndarray
    boundary_id: np.ndarray
    boundary_local: np.ndarray
    boundary_normal: np.ndarray
    boundary_area: np.ndarray
    material_id: np.ndarray
    boundary_valid: np.ndarray


def _count(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return int(value)


def load_sph_wall_samples(
    nbody, nmaterial, *, body_id, boundary_id, boundary_local, boundary_normal,
    boundary_area, material_id, boundary_valid, dtype=np.float64,
):
    """Snapshot (B,) columns sorted by body and globally unique boundary ID.

    Local offsets from the COM and nonzero normals are (B,3) in the body
    frame. Normal magnitude and nonnegative area weights are preserved.
    Disabled rows remain fully defined, including body and material indices.
    IDs are nonnegative int64; body and material indices are zero-based.
    """
    nbody = _count('nbody', nbody)
    nmaterial = _count('nmaterial', nmaterial)
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError('dtype must be float32 or float64')
    valid = np.asarray(boundary_valid)
    if valid.ndim != 1 or valid.dtype.kind != 'b':
        raise ValueError('boundary_valid must be a boolean vector')
    size = len(valid)

    def indices(name, values, limit):
        array = np.asarray(values)
        if array.shape != (size,) or array.dtype.kind not in 'iu':
            raise ValueError(f'{name} must be an integer vector of length {size}')
        if size and (int(array.min()) < 0 or int(array.max()) >= min(limit, 2**63)):
            raise ValueError(f'{name} out of range')
        return array.astype(np.int64, copy=False)

    def geometry(name, values, shape):
        array = np.asarray(values)
        if array.shape != shape or array.dtype.kind not in 'iuf':
            raise ValueError(f'{name} must be a real array of shape {shape}')
        if name == 'boundary_area' and np.any(array < 0):
            raise ValueError('boundary_area must be nonnegative')
        with np.errstate(over='ignore'):
            array = array.astype(dtype, copy=False)
        if not np.isfinite(array).all():
            raise ValueError(f'{name} must be finite in {dtype}')
        return array

    bodies = indices('body_id', body_id, nbody)
    materials = indices('material_id', material_id, nmaterial)
    identities = indices('boundary_id', boundary_id, 2**63)
    if np.unique(identities).size != size:
        raise ValueError('duplicate boundary_id')
    local = geometry('boundary_local', boundary_local, (size, 3))
    normal = geometry('boundary_normal', boundary_normal, (size, 3))
    if np.any(~normal.any(axis=1)):
        raise ValueError('boundary_normal must be nonzero')
    area = geometry('boundary_area', boundary_area, (size,))

    order = np.lexsort((identities, bodies))
    offsets = np.empty(nbody + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(np.bincount(bodies, minlength=nbody), out=offsets[1:])
    columns = [column[order] for column in (bodies, identities, local, normal, area, materials, valid)]
    for column in (offsets, *columns):
        column.setflags(write=False)
    return SphWallSamples(offsets, *columns)
