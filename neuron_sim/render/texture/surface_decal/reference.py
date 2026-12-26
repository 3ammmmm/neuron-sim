"""Oriented box decals on batched world-space surfaces."""

from typing import NamedTuple

import numpy as np

from neuron_sim.render.texture.material_atlas.reference import sample_material_atlas
from neuron_sim.render.texture.normal_texture_frame.reference import normal_texture_frame


class SurfaceDecal(NamedTuple):
    material: np.ndarray
    world_normal: np.ndarray
    source: np.ndarray
    coverage: np.ndarray
    layer_alpha: np.ndarray


def _unit(vector):
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    return vector / np.where(length > 0, length, 1)


def surface_decal(position, normal, material, geomid, valid, world, visible, depth, edge, opacity,
                  object_mask, order, matid, lod, atlas, layout, bindings, constants):
    """Composite decals in order (bottom first), returning the last contributing row or -1.

    valid and geomid are (E,...); position and unit normal append 3, material
    appends (2,3) for linear RGB and surface parameters. world (E,D,4,4) and
    visible (E,D) follow render_instances: orthogonal axes with signed scale.
    Local XY [-1,1] maps to UV [0,1], +Z faces receivers, depth[D,2] is
    inclusive local Z. object_mask[D,G] selects geom IDs. Other layer arrays
    are (D,); order permutes rows. Atlas arguments follow sample_material_atlas.

    layer_alpha in storage order is opacity times positive geometric cosine
    times a linear XY rim ramp of local width edge (zero means hard clip).
    Coverage is accumulated alpha. Blend mapped normals in world space,
    normalizing after each layer; missing maps and cancellations keep the
    previous normal. Geometry for projection never changes during blending.
    """
    shape = valid.shape
    count = matid.size
    if not shape or geomid.shape != shape or position.shape != (*shape, 3) or normal.shape != position.shape:
        raise ValueError('expected matching surface shapes and world triples')
    if material.shape != (*shape, 2, 3) or world.shape != (shape[0], count, 4, 4) or visible.shape != world.shape[:2]:
        raise ValueError('expected material pairs and one transform and visibility per environment and layer')
    if depth.shape != (count, 2) or any(row.shape != (count,) for row in (edge, opacity, order, matid, lod)):
        raise ValueError('expected one depth interval and scalar settings per layer')
    if object_mask.ndim != 2 or object_mask.shape[0] != count:
        raise ValueError('expected object_mask (D,G)')
    if any(mask.dtype != np.bool_ for mask in (valid, visible, object_mask)):
        raise TypeError('valid, visible and object_mask must be boolean')
    if any(ids.dtype.kind not in 'iu' for ids in (geomid, order, matid)):
        raise TypeError('geomid, order and matid must be integer')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(
        value.dtype != dtype for value in (normal, material, world, depth, edge, opacity, lod, constants)
    ):
        raise TypeError('expected common float32 or float64 precision')
    if not np.array_equal(np.sort(order), np.arange(count)):
        raise ValueError('order must be a permutation of layer rows')
    if not all(np.isfinite(value).all() for value in (depth, edge, opacity)) or np.any(depth[:, 0] > depth[:, 1]):
        raise ValueError('expected finite settings and ordered depth intervals')
    if np.any(edge < 0) or np.any((opacity < 0) | (opacity > 1)):
        raise ValueError('expected nonnegative edge and opacity in [0,1]')

    allowed = np.zeros((*shape, count), bool)
    surface = valid & (geomid >= 0) & (geomid < object_mask.shape[1])
    surface &= np.isfinite(position).all(-1) & np.isfinite(normal).all(-1)
    allowed[surface] = object_mask.T[geomid[surface]]
    geometric = _unit(np.where(surface[..., None], normal, 0))
    enabled = visible & np.isfinite(world).all(axis=(-2, -1))
    pose = np.where(enabled[..., None, None], world, 0)
    columns = pose[..., :3, :3].swapaxes(-1, -2)
    scale = np.linalg.norm(columns, axis=-1)
    enabled &= (scale > 0).all(-1)
    scale = np.where(scale > 0, scale, 1)
    axes = columns / scale[..., None]
    batch = (shape[0],) + (1,) * (len(shape) - 1) + (count,)
    delta = np.where(surface[..., None], position, 0)[..., None, :] - pose[..., :3, 3].reshape(*batch, 3)
    local = np.einsum('e...dj,edij->e...di', delta, axes) / scale.reshape(*batch, 3)
    facing = np.einsum('e...j,edj->e...d', geometric, axes[:, :, 2])
    margin = 1 - np.max(np.abs(local[..., :2]), axis=-1)
    inside = (margin >= 0) & (local[..., 2] >= depth[:, 0]) & (local[..., 2] <= depth[:, 1])
    ramp = np.where(edge > 0, np.clip(margin / np.where(edge > 0, edge, 1), 0, 1), 1)
    active = allowed & enabled.reshape(batch) & inside & np.isfinite(lod) & (matid >= 0) & (matid < len(bindings))
    alpha = np.where(active, opacity * np.clip(facing, 0, 1) * ramp, 0)
    uv = (local[..., :2] + 1) / 2
    values, _, sampled = sample_material_atlas(atlas, layout, bindings, constants, np.broadcast_to(matid, alpha.shape),
                                               uv, np.broadcast_to(lod, alpha.shape), alpha > 0)
    triangles = np.zeros_like(axes)
    triangles[..., 1:, :] = axes[..., :2, :]
    frame = normal_texture_frame(
        np.broadcast_to(triangles.reshape(*batch, 3, 3), (*alpha.shape, 3, 3)),
        np.broadcast_to(np.array([[0, 0], [1, 0], [0, 1]], dtype), (*alpha.shape, 3, 2)),
        np.broadcast_to(geometric[..., None, :], (*alpha.shape, 3)), alpha > 0, values[..., 1, :], sampled[..., 1],
    )

    result = material.copy()
    direction = normal.copy()
    source = np.full(shape, -1, np.intp)
    coverage = np.zeros(shape, dtype)
    for layer in order:
        weight = alpha[..., layer]
        hit = weight > 0
        amount = weight[hit, None, None]
        result[hit] = result[hit] * (1 - amount) + values[..., layer, ::2, :][hit] * amount
        mapped = frame.applied[..., layer]
        amount = weight[mapped, None]
        mixed = direction[mapped] * (1 - amount) + frame.world_normal[..., layer, :][mapped] * amount
        direction[mapped] = np.where(np.any(mixed != 0, axis=-1, keepdims=True), _unit(mixed), direction[mapped])
        source[hit] = layer
        coverage = weight + (1 - weight) * coverage
    return SurfaceDecal(result, direction, source, coverage, alpha)
