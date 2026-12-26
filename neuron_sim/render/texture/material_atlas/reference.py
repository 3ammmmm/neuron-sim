"""Material-local sampling of independently packed atlas levels."""

import numpy as np


def _axis(coord, size, mode):
    if mode == 'repeat':
        coord = coord % 1
    elif mode == 'mirror':
        phase = coord % 2
        coord = np.minimum(phase, 2 - phase)
    elif mode == 'clamp':
        coord = np.clip(coord, 0, 1)
    else:
        raise ValueError('unknown atlas address mode')
    position = coord * size - 0.5
    if mode != 'repeat' or size == 1:
        position = np.clip(position, 0, size - 1)
    base = np.floor(position)
    index = base.astype(np.intp)
    if mode == 'repeat':
        return index % size, (index + 1) % size, (position - base)[:, None]
    return index, np.minimum(index + 1, size - 1), (position - base)[:, None]


def _filter(image, rect, coords, modes):
    top, left, height, width = rect
    col0, col1, du = _axis(coords[:, 0], width, modes[0])
    row0, row1, dv = _axis(coords[:, 1], height, modes[1])

    def read(row, col):
        value = image[top + row, left + col].astype(coords.dtype, copy=False)
        return value / 255 if image.dtype == np.uint8 else value

    upper = read(row0, col0) * (1 - du) + read(row0, col1) * du
    lower = read(row1, col0) * (1 - du) + read(row1, col1) * du
    return upper * (1 - dv) + lower * dv


def _sample(atlas, chain, coords, lod, modes):
    level = np.clip(lod, 0, len(chain) - 1)
    lower = np.floor(level)
    fraction = level - lower
    result = np.zeros((level.size, 3), coords.dtype)
    for number, rect in enumerate(chain):
        weight = np.where(lower == number, 1 - fraction, np.where(lower + 1 == number, fraction, 0))
        active = weight > 0
        if active.any():
            values = _filter(atlas[number], rect, coords[active], modes)
            result[active] += values * weight[active, None]
    return result


def sample_material_atlas(atlas, layout, bindings, constants, matid, uv, lod, valid):
    """Return (values, texid, sampled) in color, normal, surface order.

    atlas[level] is shared (H,W,3) float or uint8 (/255), finest first.
    layout[texid][level] gives (top,left,height,width) in that level.
    bindings[matid][channel] is None or (texid, scale, offset, modes), with
    UV pairs for scale, offset and modes (repeat/mirror/clamp). Apply scale
    then offset before addressing relative to each rectangle's top left.

    matid, lod and valid have shape (E,...); uv appends 2. Values append
    (3,3), texid and sampled append 3. Missing bindings use constants[M,3,3]
    and -1/False. Invalid IDs, masked or nonfinite queries give zero/-1/False.
    """
    shape = matid.shape
    if not shape or lod.shape != shape or valid.shape != shape or uv.shape != (*shape, 2):
        raise ValueError('expected matching sample shapes and final UV pair')
    if matid.dtype.kind not in 'iu' or valid.dtype != np.bool_:
        raise TypeError('expected integer matid and boolean valid')
    if uv.dtype not in (np.float32, np.float64) or lod.dtype != uv.dtype:
        raise TypeError('expected matching float32 or float64 uv and lod')
    if constants.shape != (len(bindings), 3, 3) or any(len(row) != 3 for row in bindings):
        raise ValueError('expected three bindings and three constant triples per material')
    for image in atlas:
        if image.ndim != 3 or image.shape[-1] != 3 or not image.size:
            raise ValueError('expected nonempty atlas triples')
        if image.dtype != np.uint8 and image.dtype.kind != 'f':
            raise TypeError('expected uint8 or floating atlas')
    for chain in layout:
        if not 0 < len(chain) <= len(atlas):
            raise ValueError('expected a nonempty chain within atlas levels')
        for level, (top, left, height, width) in enumerate(chain):
            rows, cols = atlas[level].shape[:2]
            if min(top, left) < 0 or min(height, width) <= 0 or top + height > rows or left + width > cols:
                raise ValueError('rectangle outside atlas level')

    values = np.zeros((*shape, 3, 3), uv.dtype)
    texid = np.full((*shape, 3), -1, np.intp)
    usable = valid & np.isfinite(uv).all(axis=-1) & np.isfinite(lod)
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
            coords = uv[pixels] * np.asarray(scale, uv.dtype) + np.asarray(offset, uv.dtype)
            values[pixels, channel] = _sample(atlas, layout[index], coords, lod[pixels], modes)
            texid[pixels, channel] = index
    return values, texid, texid >= 0
