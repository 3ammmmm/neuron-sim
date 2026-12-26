"""Filter explicit UV footprints across sparse, independently stored mip chains."""

import numpy as np

from neuron_sim.render.texture.texture_mip_sample.reference import _bilinear


def _check_tiles(layout, textures, tiles):
    for (col, row), texid in tiles.items():
        if any(np.asarray(value).dtype.kind not in 'iu' for value in (col, row, texid)):
            raise TypeError('expected integer tile coordinates and texture IDs')
        if not 0 <= texid < len(layout):
            raise ValueError('tile index outside texture table')
    for sizes, chain in zip(layout, textures, strict=True):
        if not len(sizes):
            raise ValueError('empty mip chain')
        for (height, width), image in zip(sizes, chain, strict=True):
            if image.shape != (height, width, 3) or not image.size:
                raise ValueError('expected nonempty RGB matching level layout')
            if image.dtype.kind != 'f' and image.dtype != np.uint8:
                raise TypeError('expected floating or uint8 RGB')


def _gather(textures, tiles, origin, level, size, index, part):
    col, row = origin
    width, height = size
    delta, wrapped = np.divmod(index, size)
    ids = np.full(part.shape, -1, np.intp)
    colors = np.zeros((*part.shape, 3), part.dtype)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            texid = tiles.get((col + du, row + dv))
            if texid is None:
                continue
            hit = (part > 0) & (delta[..., 0] == du) & (delta[..., 1] == dv)
            if not np.any(hit):
                continue
            chain = textures[texid]
            ids[hit] = texid
            image = chain[min(level, len(chain) - 1)]
            if image.shape[:2] == (height, width):
                cols, rows = wrapped[hit].T
                colors[hit] = image[rows, cols]
                if image.dtype == np.uint8:
                    colors[hit] /= 255
            else:
                coords = (wrapped[hit].astype(part.dtype) + .5) / np.asarray(size, part.dtype)
                coords = np.where(delta[hit] != 0, delta[hit] < 0, coords)
                colors[hit] = _bilinear(image, coords)
    return ids, colors


def sample_texture_tile_set(layout, textures, tiles, uv, offsets, weights, lod, valid, default):
    """Return RGB, contributing texture IDs, normalized weights and fallback bits.

    tiles maps signed unit-square (u,v) origins to texture IDs. For
    sample shape S=(E,...), uv is S+(2,), offsets S+(N,2) in UV units,
    weights S+(N,), lod and valid S. default is a linear RGB triple.
    Trace arrays append (N,2,4): point, lower/upper LOD, TL/TR/BL/BR.
    ID -1 means absent (fallback) or inactive (zero weight, no fallback).

    Each point uses its floor tile's grid at each requested level. Transfer
    off-grid centres to the adjacent edge, filtering along it in that tile's
    resolution. Clamp level numbers independently per chain. An absent point
    tile contributes only default, in the first slot. Invalid queries give black.
    """
    shape = valid.shape
    if not shape or uv.shape != (*shape, 2) or lod.shape != shape or np.shape(default) != (3,):
        raise ValueError('expected matching sample shapes, UV pairs and RGB default')
    if weights.shape[:-1] != shape or not weights.shape[-1] or offsets.shape != (*weights.shape, 2):
        raise ValueError('expected a nonempty weighted footprint')
    if valid.dtype != np.bool_ or uv.dtype not in (np.float32, np.float64) or any(
        array.dtype != uv.dtype for array in (lod, offsets, weights)
    ):
        raise TypeError('expected boolean valid and matching float32 or float64 samples')
    _check_tiles(layout, textures, tiles)
    with np.errstate(over='ignore', invalid='ignore'):
        points = uv[..., None, :] + offsets
        total = weights.sum(axis=-1)
    active = valid & np.isfinite(lod) & np.isfinite(total) & (total > 0) & (weights >= 0).all(axis=-1)
    active &= (np.isfinite(points).all(axis=-1) | (weights == 0)).all(axis=-1)
    mass = np.where(active[..., None], weights, 0) / np.where(active, total, 1)[..., None]
    trace = np.zeros((*weights.shape, 2, 4), uv.dtype)
    ids = np.full(trace.shape, -1, np.intp)
    colors = np.zeros((*trace.shape, 3), uv.dtype)
    trace[..., 0, 0] = mass
    origins = np.floor(points)
    count = max(map(len, layout), default=1)
    levels = np.clip(lod, 0, count - 1)
    lower = np.floor(levels)
    blend = levels - lower
    corners = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.intp)
    for origin, owner in tiles.items():
        col, row = map(int, origin)
        inside = (mass > 0) & (origins[..., 0] == col) & (origins[..., 1] == row)
        for side, share in enumerate((1 - blend, blend)):
            for level in range(count):
                mask = inside & ((lower + side == level) & (share > 0))[..., None]
                if not np.any(mask):
                    continue
                height, width = layout[owner][min(level, len(layout[owner]) - 1)]
                size = np.array([width, height], uv.dtype)
                position = (points[mask] - origins[mask]) * size - .5
                base = np.floor(position)
                frac = (position - base)[:, None, :]
                factors = np.where(corners, frac, 1 - frac).prod(axis=-1)
                part = (mass * share[..., None])[mask, None] * factors
                trace[..., side, :][mask] = part
                index = base.astype(np.intp)[:, None, :] + corners
                block_ids, block_rgb = _gather(textures, tiles, (col, row), level, (width, height), index, part)
                ids[..., side, :][mask] = block_ids
                colors[..., side, :, :][mask] = block_rgb
    fallback = (ids == -1) & (trace > 0)
    colors[fallback] = default
    return (colors * trace[..., None]).sum(axis=(-4, -3, -2)), ids, trace, fallback
