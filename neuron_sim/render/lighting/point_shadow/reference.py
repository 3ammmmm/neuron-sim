"""Point-light cube depth lookup and seamless four-tap shadow comparison."""

from typing import NamedTuple

import numpy as np


class PointShadow(NamedTuple):
    face: np.ndarray
    uv: np.ndarray
    compare_depth: np.ndarray
    projected: np.ndarray
    texel_face: np.ndarray
    texel_rc: np.ndarray
    passed: np.ndarray
    visibility: np.ndarray


_NORMAL = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
_RIGHT = np.array([[0, 0, -1], [0, 0, 1], [1, 0, 0], [1, 0, 0], [1, 0, 0], [-1, 0, 0]])
_DOWN = np.cross(_RIGHT, _NORMAL)


def _address(ray):
    axis = np.argmax(np.abs(ray), axis=-1)
    component = np.take_along_axis(ray, axis[..., None], axis=-1)[..., 0]
    face = 2 * axis + (component < 0)
    major = np.abs(component)
    basis = np.stack((_RIGHT[face], _DOWN[face]), axis=-2).astype(ray.dtype)
    plane = np.einsum('...ij,...j->...i', basis, ray)
    uv = (1 + plane / np.where(major > 0, major, 1)[..., None]) * 0.5
    return face, uv, major


def _footprint(face, uv, size):
    pixel = uv * size - 0.5
    origin = np.floor(pixel)
    centers = origin[..., None, :] + np.array([[0, 0], [1, 0], [0, 1], [1, 1]], uv.dtype)
    horizontal, vertical = np.moveaxis(2 * centers + 1 - size, -1, 0)
    normal, right, down = (basis.astype(uv.dtype)[face][..., None, :] for basis in (_NORMAL, _RIGHT, _DOWN))
    rays = size * normal + horizontal[..., None] * right + vertical[..., None] * down
    faces, coords, _ = _address(rays)
    rc = np.minimum((coords[..., ::-1] * size).astype(np.intp), size - 1)
    return faces, rc, pixel - origin


def point_shadow(pnt, light_xpos, light_xmat, depth, near, far, bias, valid, *, light_valid=True):
    """Sample (E,L,6,N,N) perspective depth maps for float32/64 (E,...,3) points.

    Positions (E,L,3), local-to-world rotations (E,L,3,3) and maps may omit E.
    near, far, bias and light_valid broadcast to (E,L); valid is (E,...).
    In local space faces are +X,-X,+Y,-Y,+Z,-Z; ties prefer X then Y then Z.
    UV runs from top left (0,0) to bottom right (1,1). Right is -Z,+Z,+X,
    +X,+X,-X respectively; down is right cross face normal.

    Compare max(abs(local)) minus world-unit bias to axial depth recovered
    from [0,1] perspective depth. Both clip planes are inclusive. Zero rays,
    invalid inputs or disabled samples give -1 indices and zero numeric data.
    Outputs start with (E,...,L); taps TL,TR,BL,BR use the same face tie rule
    on their extended center rays, then floor UV*N (1 belongs to N-1).
    Bad map values fail only their own tap, without renormalizing weights.
    """
    if valid.ndim < 1 or pnt.shape != (*valid.shape, 3):
        raise ValueError('expected pnt (E,...,3) and valid (E,...)')
    dtype = pnt.dtype
    light_valid = np.asarray(light_valid)
    if dtype not in (np.float32, np.float64) or valid.dtype != bool or light_valid.dtype != bool:
        raise TypeError('expected floating points and boolean masks')
    if depth.ndim not in (4, 5) or depth.shape[-3] != 6 or depth.shape[-1] != depth.shape[-2] or not depth.shape[-1]:
        raise ValueError('expected six nonempty square maps per light')
    nenv, nlight, size = valid.shape[0], depth.shape[-4], depth.shape[-1]
    lights = (nenv, nlight)
    layout = (nenv,) + (1,) * (valid.ndim - 1) + (nlight,)
    if light_xpos.ndim not in (2, 3) or light_xpos.shape[-2:] != (nlight, 3):
        raise ValueError('expected one position per light')
    if light_xmat.ndim not in (3, 4) or light_xmat.shape[-3:] != (nlight, 3, 3):
        raise ValueError('expected one rotation per light')
    pos = np.broadcast_to(np.asarray(light_xpos, dtype), (*lights, 3)).reshape(*layout, 3)
    rot = np.broadcast_to(np.asarray(light_xmat, dtype), (*lights, 3, 3))
    maps = np.broadcast_to(np.asarray(depth, dtype), (*lights, 6, size, size))
    near, far, bias = (np.broadcast_to(np.asarray(value, dtype), lights).reshape(layout)
                       for value in (near, far, bias))
    with np.errstate(invalid='ignore', over='ignore'):
        local = np.einsum('e...li,elij->e...lj', pnt[..., None, :] - pos, rot)
    finite = np.isfinite(local).all(axis=-1)
    face, uv, major = _address(np.where(finite[..., None], local, 0))
    projected = valid[..., None] & np.broadcast_to(light_valid, lights).reshape(layout) & finite
    projected &= (near > 0) & (near < far) & np.isfinite(far) & np.isfinite(bias) & (near <= major) & (major <= far)
    receiver = np.where(projected, major, 0) - np.where(projected, bias, 0)
    faces, rc, fraction = _footprint(face, uv, size)
    env = np.arange(nenv).reshape((nenv,) + (1,) * (valid.ndim + 1))
    stored = maps[env, np.arange(nlight)[:, None], faces, rc[..., 0], rc[..., 1]]
    usable = projected[..., None] & (stored >= 0) & (stored <= 1)
    sample = np.where(usable, stored, 0)
    front = np.where(projected, near, 1)[..., None]
    back = np.where(projected, far, 1)[..., None]
    recovered = front / ((1 - sample) + sample * (front / back))
    passed = usable & (receiver[..., None] <= np.where(sample == 1, back, recovered))
    dx, dy = fraction[..., 0], fraction[..., 1]
    upper = (1 - dx) * passed[..., 0] + dx * passed[..., 1]
    lower = (1 - dx) * passed[..., 2] + dx * passed[..., 3]
    visibility = (1 - dy) * upper + dy * lower
    return PointShadow(np.where(projected, face, -1), np.where(projected[..., None], uv, 0), receiver, projected,
                       np.where(projected[..., None], faces, -1), np.where(projected[..., None, None], rc, -1),
                       passed, visibility)
