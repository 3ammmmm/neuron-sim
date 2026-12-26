"""Linear environment lighting from a shared latitude-longitude mip chain."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="environment_light",
    summary="Linear environment lighting from a shared latitude-longitude mip chain.",
    reference=("environment_light",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)


def _uv(direction):
    east, north, up = np.moveaxis(direction, -1, 0)
    radius = np.hypot(east, north)
    longitude = np.where(radius == 0, 0, np.arctan2(north, east))
    return 0.5 + longitude / (2 * np.pi), np.arctan2(radius, up) / np.pi


def _sample(texture, longitude, latitude):
    height, width = texture.shape[:2]
    col = longitude * width - 0.5
    row = np.clip(latitude * height - 0.5, 0, height - 1)
    left, top = np.floor(col), np.floor(row)
    across, down = (col - left)[:, None], (row - top)[:, None]
    left, top = left.astype(np.intp), top.astype(np.intp)

    def horizontal(index):
        first = texture[index, left % width].astype(col.dtype, copy=False)
        second = texture[index, (left + 1) % width].astype(col.dtype, copy=False)
        return first * (1 - across) + second * across

    color = horizontal(top) * (1 - down) + horizontal(np.minimum(top + 1, height - 1)) * down
    return color / 255 if texture.dtype == np.uint8 else color


def environment_light(normal, view, valid, base_rgb, mat_specular, roughness, env_xmat, levels):
    """Return diffuse light, specular light, linear RGB and a hit mask.

    Pixel scalars have shape (E,...), vectors append 3. View points to the
    camera. Columns of (3,3) or (E,3,3) env_xmat are map axes in world space.
    +Z is the top pole, +X is at U=.5 (also the pole convention), +Y at .75.
    Shared (H,W,3) levels are finest first, float RGB or normalized uint8.
    Diffuse uses level zero; specular LOD varies linearly over roughness [0,1].
    Zero or nonfinite directions and nonfinite material inputs give black/False.
    """
    shape = valid.shape
    vectors = normal, view, base_rgb
    if not shape or any(field.shape != (*shape, 3) for field in vectors):
        raise ValueError('expected (E,...) mask and (E,...,3) vectors')
    if mat_specular.shape != shape or roughness.shape != shape or env_xmat.shape not in ((3, 3), (shape[0], 3, 3)):
        raise ValueError('expected per-pixel material and shared or per-environment rotation')
    dtype = normal.dtype
    fields = (*vectors, mat_specular, roughness, env_xmat)
    shared = all(field.dtype == dtype for field in fields)
    if valid.dtype != np.bool_ or dtype not in (np.float32, np.float64) or not shared:
        raise TypeError('expected boolean mask and shared float32 or float64 precision')
    if not len(levels) or any(level.ndim != 3 or level.shape[2] != 3 or not level.size for level in levels):
        raise ValueError('expected nonempty RGB mip levels')
    if any(level.dtype.kind != 'f' and level.dtype != np.uint8 for level in levels):
        raise TypeError('expected float or uint8 RGB')

    hit = valid & np.isfinite(mat_specular) & np.isfinite(roughness)
    for field in vectors:
        hit &= np.isfinite(field).all(axis=-1)
    hit &= np.any(normal != 0, axis=-1) & np.any(view != 0, axis=-1)
    rotation = np.broadcast_to(env_xmat, (shape[0], 3, 3))
    hit &= np.isfinite(rotation).all(axis=(1, 2)).reshape((shape[0],) + (1,) * (valid.ndim - 1))

    def unit(field):
        selected = field[hit]
        scaled = selected / np.max(np.abs(selected), axis=-1, keepdims=True)
        return scaled / np.linalg.norm(scaled, axis=-1, keepdims=True)

    surface, eye = unit(normal), unit(view)
    reflected = 2 * np.sum(surface * eye, axis=-1, keepdims=True) * surface - eye
    axes = rotation[np.nonzero(hit)[0]]
    diffuse = np.zeros_like(normal)
    specular = np.zeros_like(normal)
    rgb = np.zeros_like(normal)
    diffuse[hit] = _sample(levels[0], *_uv(np.einsum('ni,nij->nj', surface, axes)))
    longitude, latitude = _uv(np.einsum('ni,nij->nj', reflected, axes))
    lod = np.clip(roughness[hit], 0, 1) * (len(levels) - 1)
    filtered = np.zeros_like(surface)
    for index, texture in enumerate(levels):
        weight = 1 - np.abs(lod - index)
        active = weight > 0
        if np.any(active):
            filtered[active] += weight[active, None] * _sample(texture, longitude[active], latitude[active])
    specular[hit] = filtered
    rgb[hit] = base_rgb[hit] * diffuse[hit] + mat_specular[hit, None] * filtered
    return diffuse, specular, rgb, hit
