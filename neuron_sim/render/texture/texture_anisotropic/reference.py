"""Batched major-axis quadrature over local RGB atlas mip chains."""

import numpy as np

from neuron_sim.render.texture.material_atlas.reference import _sample


def _axes(dx, dy):
    """Factor the traceless part of J Jᵀ before squaring away near-circle differences."""
    exponent = np.frexp(np.maximum(abs(dx), abs(dy)).max(axis=1))[1]
    ux, vx = np.ldexp(dx, -exponent[:, None]).T
    uy, vy = np.ldexp(dy, -exponent[:, None]).T
    uu, vv = ux * ux + uy * uy, vx * vx + vy * vy
    plus, minus = ux + vy, ux - vy
    skew, shear = vx - uy, vx + uy
    delta = plus * minus - skew * shear
    cross = plus * shear + skew * minus
    gap = np.hypot(delta, cross)
    major = np.sqrt((uu + vv + gap) * .5)
    minor = np.where(gap == 0, major, abs(ux * vy - uy * vx) / np.where(major > 0, major, 1))
    diagonal = gap + abs(delta)
    direction = np.stack((np.where(delta >= 0, diagonal, cross),
                          np.where(delta >= 0, cross, diagonal)), axis=1)
    norm = np.hypot(*direction.T)
    direction /= np.where(norm > 0, norm, 1)[:, None]
    return np.ldexp(major, exponent), np.ldexp(minor, exponent), direction


def _usable(atlas, layout, ids, uv, duvdx, duvdy, valid, max_samples):
    shape = ids.shape
    vectors = (uv, duvdx, duvdy)
    if not shape or valid.shape != shape or any(vector.shape != (*shape, 2) for vector in vectors):
        raise ValueError('expected matching sample shapes and final UV pairs')
    if ids.dtype.kind not in 'iu' or valid.dtype != np.bool_:
        raise TypeError('expected integer IDs and boolean valid')
    if uv.dtype not in (np.float32, np.float64) or any(vector.dtype != uv.dtype for vector in vectors):
        raise TypeError('expected matching float32 or float64 coordinates and gradients')
    if isinstance(max_samples, bool) or not isinstance(max_samples, (int, np.integer)) or not 1 <= max_samples <= 16:
        raise ValueError('max_samples must be an integer from 1 to 16')
    for image in atlas:
        if image.ndim != 3 or image.shape[-1] != 3 or not image.size:
            raise ValueError('expected nonempty RGB atlas levels')
        if image.dtype != np.uint8 and image.dtype.kind != 'f':
            raise TypeError('expected uint8 or floating atlas')

    for chain in layout:
        if not 0 < len(chain) <= len(atlas):
            raise ValueError('expected a nonempty chain within atlas levels')
        for level, (top, left, height, width) in enumerate(chain):
            rows, cols = atlas[level].shape[:2]
            if min(top, left) < 0 or min(height, width) <= 0 or top + height > rows or left + width > cols:
                raise ValueError('rectangle outside atlas level')
    usable = valid.copy()
    for vector in vectors:
        usable &= np.isfinite(vector).all(axis=-1)
    return usable


def _check_modes(modes):
    if len(modes) != 2 or any(mode not in ('clamp', 'mirror', 'repeat') for mode in modes):
        raise ValueError('expected two atlas address modes')


def _filter(atlas, chain, uv, duvdx, duvdy, modes, max_samples):
    size = np.asarray(chain[0][2:][::-1], uv.dtype)
    with np.errstate(over='ignore', invalid='ignore'):
        major, minor, direction = _axes(duvdx * size, duvdy * size)
    finite = np.isfinite(uv).all(axis=-1) & np.isfinite(major) & np.isfinite(minor)
    coords = uv[finite]
    span = direction[finite] * major[finite, None] / size
    short = np.maximum(minor[finite], 1)
    lod = np.log2(short)
    count = np.clip(np.ceil(major[finite] / short), 1, int(max_samples))
    total = np.zeros((len(coords), 3), uv.dtype)
    usable = np.ones(len(coords), bool)
    for tap in range(max_samples):
        active = usable & (count > tap)
        if not active.any():
            break
        offset = (tap + .5) / count[active] - .5
        with np.errstate(over='ignore'):
            points = coords[active] + span[active] * offset[:, None]
        inside = np.isfinite(points).all(axis=1)
        usable[active] = inside
        active &= usable
        total[active] += _sample(atlas, chain, points[inside], lod[active], modes)
    rgb = np.zeros((len(uv), 3), uv.dtype)
    finite[finite] = usable
    rgb[finite] = total[usable] / count[usable, None]
    return rgb, finite


def sample_texture_anisotropic(atlas, layout, texid, uv, duvdx, duvdy, valid, *,
                               modes=('clamp', 'clamp'), max_samples=16):
    """Return (rgb, sampled) for (E,...) integer texid and boolean valid.

    UV and both pixel derivatives append (u,v) in one float precision.
    As in material_atlas, atlas[level] is shared float or uint8 RGB and
    layout[texid][level] is (top,left,height,width), finest first. Each UV
    axis clamps, repeats or mirrors inside each level's own rectangle.

    In base texels, use log2(max(1, minor)) clamped to the chain, averaging
    ceil(major/max(1, minor)) midpoint taps across the full major diameter,
    limited to [1,max_samples]. A point or circular footprint samples once;
    a line stays at level zero. Masked, unknown or nonfinite queries and
    unrepresentable footprints yield black/False, not valid black/True.
    """
    sampled = _usable(atlas, layout, texid, uv, duvdx, duvdy, valid, max_samples)
    _check_modes(modes)
    sampled &= (texid >= 0) & (texid < len(layout))
    rgb = np.zeros((*texid.shape, 3), uv.dtype)
    for index, chain in enumerate(layout):
        pixels = sampled & (texid == index)
        if not pixels.any():
            continue
        rgb[pixels], sampled[pixels] = _filter(atlas, chain, uv[pixels], duvdx[pixels], duvdy[pixels],
                                               modes, max_samples)
    return rgb, sampled


def sample_material_anisotropic(atlas, layout, bindings, constants, matid, uv, duvdx, duvdy, valid, *, max_samples=16):
    """Return (values, texid, sampled) in material_atlas color, normal, surface order.

    Each (texid, scale, offset, modes) scales both derivatives but translates
    only UV. Filter each transformed footprint as in sample_texture_anisotropic.
    None uses constants[material, channel] and -1/False. Invalid queries give
    zero/-1/False; overflow after binding affects only the bound channel.
    """
    usable = _usable(atlas, layout, matid, uv, duvdx, duvdy, valid, max_samples)
    if constants.shape != (len(bindings), 3, 3) or any(len(row) != 3 for row in bindings):
        raise ValueError('expected three bindings and three constant triples per material')
    values = np.zeros((*matid.shape, 3, 3), uv.dtype)
    texid = np.full((*matid.shape, 3), -1, np.intp)
    for material, channels in enumerate(bindings):
        pixels = usable & (matid == material)
        if not pixels.any():
            continue
        values[pixels] = constants[material]
        for channel, binding in enumerate(channels):
            if binding is None:
                continue
            index, scale, offset, modes = binding
            if not 0 <= index < len(layout):
                raise ValueError('unknown texture binding')
            _check_modes(modes)
            scale = np.asarray(scale, uv.dtype)
            with np.errstate(over='ignore', invalid='ignore'):
                coords = uv[pixels] * scale + np.asarray(offset, uv.dtype)
                dx, dy = duvdx[pixels] * scale, duvdy[pixels] * scale
            values[pixels, channel], finite = _filter(atlas, layout[index], coords, dx, dy, modes, max_samples)
            texid[pixels, channel] = np.where(finite, index, -1)
    return values, texid, texid >= 0
