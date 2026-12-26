"""Cubemap radiance projection and order-two Lambertian irradiance."""

import numpy as np


def _basis(direction):
    east, north, up = np.moveaxis(direction, -1, 0)
    terms = np.stack((np.ones_like(up), east, north, up, east * north, north * up,
                      3 * up**2 - 1, east * up, east**2 - north**2), axis=-1)
    scale = np.array([1, 3, 3, 3, 15, 15, 5 / 4, 15, 15 / 4], direction.dtype)
    return terms * np.sqrt(scale / (4 * np.pi))


def _quadrature(size, dtype):
    edge = np.linspace(-1, 1, size + 1, dtype=dtype)
    center = (edge[1:] + edge[:-1]) / 2
    across, down = np.meshgrid(center, center)
    one = np.ones_like(across)
    rays = np.array([(one, -down, -across), (-one, -down, across),
                     (across, one, down), (across, -one, -down),
                     (across, -down, one), (-across, -down, -one)])
    direction = np.moveaxis(rays, 1, -1) / np.sqrt(1 + across**2 + down**2)[..., None]
    horizontal, vertical = np.meshgrid(edge, edge)
    primitive = np.arctan2(horizontal * vertical, np.sqrt(1 + horizontal**2 + vertical**2))
    solid_angle = np.diff(np.diff(primitive, axis=0), axis=1)
    return _basis(direction) * solid_angle[..., None]


def environment_diffuse(cubemap, face_valid, env_xmat, normal, valid):
    """Return local radiance SH (E,9,3), linear irradiance (E,...,3) and hit (E,...).

    Linear RGB (E,6,N,N,3), face_valid (E,6) and local-to-world rotation
    env_xmat (E,3,3) may each omit E. Faces +X,-X,+Y,-Y,+Z,-Z have right
    axes -Z,+Z,+X,+X,+X,-X; rows increase along right cross face normal.
    Disabled or nonfinite faces contribute zero without rescaling the rest.
    Orthonormal real SH order: 1,x,y,z,xy,yz,3z²-1,xz,x²-y².

    World normals append 3 to valid.shape. Missing light, invalid surfaces,
    zero/nonfinite normals or nonfinite rotations give black and False.
    Irradiance is not clamped or divided by pi.
    """
    if not valid.ndim or normal.shape != (*valid.shape, 3):
        raise ValueError('expected valid (E,...) and normal (E,...,3)')
    nenv = valid.shape[0]
    size = cubemap.shape[-2] if cubemap.ndim >= 2 else 0
    layout = (6, size, size, 3)
    if not size or cubemap.shape not in (layout, (nenv, *layout)):
        raise ValueError('expected six nonempty square RGB faces')
    if face_valid.shape not in ((6,), (nenv, 6)) or env_xmat.shape not in ((3, 3), (nenv, 3, 3)):
        raise ValueError('expected shared or per-environment face mask and rotation')
    dtype = normal.dtype
    if dtype not in (np.float32, np.float64) or cubemap.dtype != dtype or env_xmat.dtype != dtype:
        raise TypeError('expected matching float32 or float64 inputs')
    if valid.dtype != bool or face_valid.dtype != bool:
        raise TypeError('expected boolean masks')

    enabled = face_valid & np.isfinite(cubemap).all(axis=(-3, -2, -1))
    rgb = np.where(enabled[..., None, None, None], cubemap, 0)
    weights = _quadrature(size, dtype)
    projected = (weights.swapaxes(-1, -2) @ rgb).sum(axis=-3)
    coeff = np.broadcast_to(projected.sum(axis=-3), (nenv, 9, 3)).copy()
    bands = np.pi * np.array([1, 2 / 3, 2 / 3, 2 / 3, .25, .25, .25, .25, .25], dtype)
    convolved = coeff * bands[:, None]

    rotation = np.broadcast_to(env_xmat, (nenv, 3, 3))
    ready = enabled.any(axis=-1) & np.isfinite(rotation).all(axis=(1, 2))
    hit = valid & ready.reshape((nenv,) + (1,) * (valid.ndim - 1))
    hit &= np.isfinite(normal).all(axis=-1) & (normal != 0).any(axis=-1)
    selected = normal[hit]
    selected /= np.max(np.abs(selected), axis=-1, keepdims=True)
    selected /= np.linalg.norm(selected, axis=-1, keepdims=True)
    env = np.nonzero(hit)[0]
    local = np.einsum('ni,nij->nj', selected, rotation[env])
    irradiance = np.zeros_like(normal)
    irradiance[hit] = np.einsum('ni,nij->nj', _basis(local), convolved[env])
    return coeff, irradiance, hit
