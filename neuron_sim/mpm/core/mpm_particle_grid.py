"""Force-free MPM particle-to-grid transfer on a Cartesian node grid."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_particle_grid",
    summary="Force-free MPM particle-to-grid transfer on a Cartesian node grid.",
    reference=("run",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)


def run(position, mass, velocity, valid, origin, spacing, grid_shape):
    """Return fresh mass (env, nx, ny, nz) and momentum (..., 3) arrays.

    Position and velocity are (env, particle, 3); mass and boolean valid are
    (env, particle). All particle floats share one dtype. Grid geometry is
    shared: node i is at origin + i * spacing (scalar or per-axis spacing).
    The closed box includes both endpoint nodes. Invalid slots and particles
    outside the box contribute nothing. Each cell uses trilinear hat weights:
    multiply the three linear factors and deposit w*m and w*m*v at each corner.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or mass.dtype != dtype or velocity.dtype != dtype:
        raise TypeError("particle floats must share dtype float32 or float64")
    if valid.dtype != np.bool_:
        raise TypeError("valid must be boolean")
    if (mass.ndim != 2 or valid.shape != mass.shape or position.shape != (*mass.shape, 3)
            or velocity.shape != position.shape):
        raise ValueError("inconsistent particle shapes")

    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 2):
        raise ValueError("grid_shape must specify at least two nodes per axis")
    origin = np.asarray(origin, dtype=dtype)
    spacing = np.asarray(spacing, dtype=dtype)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("origin must be a finite 3-vector")
    if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("spacing must be positive and finite")

    last = shape.astype(np.intp) - 1
    upper = origin + last.astype(dtype) * spacing
    active = valid & np.all((position >= origin) & (position <= upper), axis=-1)
    point = np.where(active[..., None], position, origin)
    coord = np.where(point == upper, last.astype(dtype), (point - origin) / spacing)
    base = np.minimum(np.floor(coord).astype(np.intp), last - 1)
    fraction = np.minimum(coord - base.astype(dtype), dtype.type(1))
    mass = np.where(active, mass, 0)
    velocity = np.where(active[..., None], velocity, 0)

    env = np.arange(mass.shape[0])[:, None]
    grid_mass = np.zeros((mass.shape[0], *shape), dtype=dtype)
    grid_momentum = np.zeros((*grid_mass.shape, 3), dtype=dtype)
    for corner in np.ndindex(2, 2, 2):
        weight = np.where(corner, fraction, 1 - fraction).prod(axis=-1)
        contribution = weight * mass
        index = (env, *np.moveaxis(base + corner, -1, 0))
        np.add.at(grid_mass, index, contribution)
        np.add.at(grid_momentum, index, contribution[..., None] * velocity)
    return grid_mass, grid_momentum
