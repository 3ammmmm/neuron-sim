"""Batched explicit-LOD filtering of shared RGB mip chains."""

import numpy as np


def _axis(coord, size):
    position = np.clip(coord * size - 0.5, 0, size - 1)
    left = np.floor(position)
    index = left.astype(np.intp)
    return index, np.minimum(index + 1, size - 1), (position - left)[:, None]


def _bilinear(texture, uv):
    height, width = texture.shape[:2]
    col0, col1, du = _axis(uv[:, 0], width)
    row0, row1, dv = _axis(uv[:, 1], height)

    def horizontal(row):
        left = texture[row, col0].astype(uv.dtype, copy=False)
        right = texture[row, col1].astype(uv.dtype, copy=False)
        if texture.dtype == np.uint8:
            left, right = left / 255, right / 255
        return left * (1 - du) + right * du

    return horizontal(row0) * (1 - dv) + horizontal(row1) * dv


def sample_texture_mip(layout, textures, texid, uv, lod, valid):
    """Return (rgb, sampled) for shade_surface, in UV precision and bool.

    layout[texid][level] is (height, width), finest first. The matching runtime
    textures[texid][level] is shared (H,W,3) float RGB or uint8 RGB / 255.
    texid, lod and valid have shape (E,...); uv appends (u,v). UV starts at
    the top left edge, with centres at ((col+.5)/W, (row+.5)/H). Clamp each
    axis to the outer centres (a singleton axis is constant) and LOD to the
    chain endpoints. Missing IDs, masked or nonfinite queries give black/False.
    """
    shape = texid.shape
    if not shape or valid.shape != shape or lod.shape != shape or uv.shape != (*shape, 2):
        raise ValueError("expected matching sample shapes and a final UV pair")
    if texid.dtype.kind not in 'iu' or valid.dtype != np.bool_:
        raise TypeError("expected integer texid and boolean valid")
    if uv.dtype not in (np.float32, np.float64) or lod.dtype != uv.dtype:
        raise TypeError("uv and lod must share float32 or float64 precision")

    sampled = valid & (texid >= 0) & (texid < len(layout)) & np.isfinite(lod) & np.isfinite(uv).all(axis=-1)
    rgb = np.zeros((*shape, 3), dtype=uv.dtype)
    for index, (sizes, chain) in enumerate(zip(layout, textures, strict=True)):
        if not len(sizes):
            raise ValueError("expected at least one level per texture")
        pixels = sampled & (texid == index)
        coords = np.clip(uv[pixels], 0, 1)
        level = np.clip(lod[pixels], 0, len(sizes) - 1)
        lower = np.floor(level)
        fraction = level - lower
        color = np.zeros((level.size, 3), dtype=uv.dtype)
        for number, ((height, width), texture) in enumerate(zip(sizes, chain, strict=True)):
            if texture.shape != (height, width, 3) or not texture.size:
                raise ValueError("expected nonempty RGB matching the level layout")
            if texture.dtype != np.uint8 and texture.dtype.kind != 'f':
                raise TypeError("expected uint8 or floating RGB")
            active = (lower == number) | ((lower + 1 == number) & (fraction > 0))
            if np.any(active):
                weight = np.where(lower[active] == number, 1 - fraction[active], fraction[active])
                color[active] += _bilinear(texture, coords[active]) * weight[:, None]
        rgb[pixels] = color
    return rgb, sampled
