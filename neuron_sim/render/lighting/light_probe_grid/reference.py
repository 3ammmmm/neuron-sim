"""First-order directional lighting on a regular world-space lattice."""

import numpy as np


def light_probe_grid(origin, spacing, coeff, probe_valid, occlusion, position, normal, valid):
    """Return unclipped linear RGB and a sampling mask for (E,...) surfaces.

    World position and normal append 3 to valid.shape. Origin and positive
    spacing are XYZ triples. Probe arrays use (X,Y,Z) or (E,X,Y,Z); coeff
    appends (4,3) for RGB multiplying (1,nx,ny,nz) of the unit world normal.
    Trilinear weights are multiplied by 1 - occlusion and renormalized over
    valid probes. Occlusion is in [0,1]. The grid includes both endpoints.
    Outside, invalid, nonfinite or zero-normal queries and empty support
    return black/False; a sampled black value is still valid.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (origin, spacing, coeff, occlusion, normal)
    ):
        raise TypeError('expected matching float32 or float64 inputs')
    if valid.dtype != bool or probe_valid.dtype != bool:
        raise TypeError('expected boolean masks')
    if not valid.ndim or position.shape != (*valid.shape, 3) or normal.shape != position.shape:
        raise ValueError('expected (E,...) surfaces with XYZ vectors')
    if origin.shape != (3,) or spacing.shape != (3,) or not np.isfinite(origin).all() or not np.all(
        np.isfinite(spacing) & (spacing > 0)
    ):
        raise ValueError('expected finite XYZ origin and positive finite spacing')
    grid = probe_valid.shape
    if len(grid) not in (3, 4) or (len(grid) == 4 and grid[0] != valid.shape[0]) or not all(grid[-3:]):
        raise ValueError('expected a nonempty XYZ lattice, shared or per environment')
    if coeff.shape != (*grid, 4, 3) or occlusion.shape != grid:
        raise ValueError('inconsistent probe fields')

    last = np.array(grid[-3:], dtype=np.intp) - 1
    end = origin + last.astype(dtype) * spacing
    inside = valid & np.all((position >= origin) & (position <= end), axis=-1)
    inside &= np.isfinite(normal).all(axis=-1) & np.any(normal != 0, axis=-1)
    points = position[inside]
    coord = np.where(points == end, last.astype(dtype), (points - origin) / spacing)
    base = np.minimum(np.floor(coord).astype(np.intp), last)
    frac = np.minimum(coord - base.astype(dtype), 1)
    unit = normal[inside]
    unit /= np.max(np.abs(unit), axis=-1, keepdims=True)
    unit /= np.linalg.norm(unit, axis=-1, keepdims=True)

    env = (np.nonzero(inside)[0],) if len(grid) == 4 else ()
    total = np.zeros(len(points), dtype)
    color = np.zeros_like(points)
    for corner in np.ndindex(2, 2, 2):
        index = env + tuple(np.minimum(base + corner, last).T)
        spatial = np.prod(np.where(corner, frac, 1 - frac), axis=-1)
        weight = spatial * np.where(probe_valid[index], 1 - occlusion[index], 0)
        active = weight > 0
        terms = coeff[tuple(axis[active] for axis in index)]
        incoming = terms[:, 0] + np.einsum('ni,nic->nc', unit[active], terms[:, 1:])
        color[active] += weight[active, None] * incoming
        total[active] += weight[active]

    sampled = np.zeros_like(valid)
    sampled[inside] = total > 0
    rgb = np.zeros_like(position)
    rgb[sampled] = color[total > 0] / total[total > 0, None]
    return rgb, sampled
