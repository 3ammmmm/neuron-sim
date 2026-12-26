"""Batched nearest-neighbour lookup in shared 2-D RGB textures."""

import numpy as np


def sample_texture(textures, texid, uv, valid):
    """Return RGB in uv precision and a boolean sample mask.

    Each textures[texid] is (H,W,3), floating RGB or uint8 RGB scaled by 1/255.
    Integer texid and boolean valid share shape (nenv,...); uv appends (u,v).
    The top left edge is (0,0); column c, row r has centre ((c+.5)/W,(r+.5)/H).
    Clamp to edge, breaking internal ties toward the larger index. Invalid pixels,
    nonfinite UVs and missing IDs (-1 or any out-of-range ID) yield black/False.
    """
    if texid.ndim < 1 or valid.shape != texid.shape or uv.shape != (*texid.shape, 2):
        raise ValueError("texid and valid must match and uv must append two coordinates")
    if texid.dtype.kind not in 'iu' or valid.dtype != np.bool_ or uv.dtype not in (np.float32, np.float64):
        raise TypeError("expected integer texid, boolean valid and float32 or float64 uv")

    sampled = valid & (texid >= 0) & (texid < len(textures)) & np.isfinite(uv).all(axis=-1)
    coords = np.clip(np.where(sampled[..., None], uv, 0), 0, 1)
    rgb = np.zeros((*texid.shape, 3), dtype=uv.dtype)
    for index, texture in enumerate(textures):
        if texture.ndim != 3 or texture.shape[-1] != 3 or not texture.size:
            raise ValueError("expected nonempty (H,W,3) textures")
        if texture.dtype != np.uint8 and texture.dtype.kind != 'f':
            raise TypeError("expected uint8 or floating RGB")
        height, width = texture.shape[:2]
        col = np.minimum((coords[..., 0] * width).astype(np.intp), width - 1)
        row = np.minimum((coords[..., 1] * height).astype(np.intp), height - 1)
        color = texture[row, col].astype(uv.dtype, copy=False)
        if texture.dtype == np.uint8:
            color = color / 255
        rgb = np.where((sampled & (texid == index))[..., None], color, rgb)
    return rgb, sampled
