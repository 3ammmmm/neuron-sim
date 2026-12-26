"""Stable indexed draws for external renderers."""

from typing import NamedTuple

import numpy as np


class RenderDrawBatches(NamedTuple):
    group_key: np.ndarray
    group_offset: np.ndarray
    group_count: np.ndarray
    instance_id: np.ndarray
    source_index: np.ndarray
    source_slot: np.ndarray
    inverse: np.ndarray
    draw_group: np.ndarray
    draw_args: np.ndarray
    draw_count: np.ndarray


def _integer(table):
    table = np.asarray(table)
    if table.dtype.kind not in 'iu' or np.any(table < -(2**31)) or np.any(table >= 2**31):
        raise ValueError('expected integer values representable as int32')
    return table.astype(np.int32, copy=False)


def run(visibility, mesh_id, material_id, draw_class, mesh_range) -> RenderDrawBatches:
    """Group RenderVisibility survivors without treating opaque IDs as indices.

    Static (I,) vectors define the lexicographic group_key (G,3), including
    hidden groups. mesh_range (M,3) holds first index, index count and signed
    base vertex. Zero-length meshes contribute no drawable instances.

    Dynamic int32 tables start with (env, camera). group_offset (G+1,) is
    exclusive with a terminal total; group_count (G,) gives segment lengths.
    Within each segment retain visibility order. instance_id, source_index and
    source_slot (I,) identify the original ID, static row and packed transform
    slot. inverse (I,) maps static rows back to batch slots. Missing indices
    and IDs are -1. The first draw_count rows of draw_group (G,) and draw_args
    (G,5) give group number and (index count, instance count, first index,
    base vertex, first instance). Unused draw rows have group -1 and zero args.
    """
    visible = np.asarray(visibility.visible)
    ids = _integer(visibility.instance_id)
    count = _integer(visibility.count)
    if visible.ndim != 3 or visible.dtype != np.bool_ or ids.shape != visible.shape:
        raise ValueError('expected visible mask and packed IDs of shape (env, camera, instance)')
    views = visible.shape[:2]
    ninstance = visible.shape[-1]
    if count.shape != views or not np.array_equal(count, visible.sum(axis=-1)):
        raise ValueError('count must match visible instances per camera')
    if np.any((ids < 0) & (np.arange(ninstance) < count[..., None])):
        raise ValueError('packed instance IDs must be nonnegative within count')
    mesh_id, material_id, draw_class, ranges = map(_integer, (mesh_id, material_id, draw_class, mesh_range))
    if any(field.shape != (ninstance,) for field in (mesh_id, material_id, draw_class)):
        raise ValueError('expected one static key per instance')
    if ranges.ndim != 2 or ranges.shape[1] != 3 or np.any(ranges[:, :2] < 0):
        raise ValueError('expected mesh_range (M,3) with nonnegative first index and index count')
    if np.any(mesh_id < 0) or np.any(mesh_id >= len(ranges)):
        raise ValueError('mesh_id outside mesh_range')

    keys = np.column_stack((mesh_id, material_id, draw_class))
    groups, labels = np.unique(keys, axis=0, return_inverse=True)
    labels = labels.ravel()
    order = np.argsort(labels, kind='stable')
    order = order[ranges[mesh_id[order], 1] != 0]
    ordered = visible[..., order]
    env, camera, rank = np.nonzero(ordered)
    slot = ordered.cumsum(axis=-1, dtype=np.int32)[env, camera, rank] - 1
    source = order[rank]
    packed = visible.cumsum(axis=-1, dtype=np.int32)[env, camera, source] - 1

    sizes = np.zeros((*views, len(groups)), np.int32)
    np.add.at(sizes, (env, camera, labels[source]), 1)
    offsets = np.zeros((*views, len(groups) + 1), np.int32)
    np.cumsum(sizes, axis=-1, out=offsets[..., 1:])
    instance_id = np.full(visible.shape, -1, np.int32)
    source_index = np.full_like(instance_id, -1)
    source_slot = np.full_like(instance_id, -1)
    inverse = np.full_like(instance_id, -1)
    instance_id[env, camera, slot] = ids[env, camera, packed]
    source_index[env, camera, slot] = source
    source_slot[env, camera, slot] = packed
    inverse[env, camera, source] = slot

    active = sizes != 0
    draw_group = np.full_like(sizes, -1)
    draw_args = np.zeros((*sizes.shape, 5), np.int32)
    env, camera, group = np.nonzero(active)
    draw = active.cumsum(axis=-1, dtype=np.int32)[env, camera, group] - 1
    first, length, base = ranges[groups[group, 0]].T
    draw_group[env, camera, draw] = group
    draw_args[env, camera, draw] = np.column_stack((
        length, sizes[env, camera, group], first, base, offsets[env, camera, group],
    ))
    return RenderDrawBatches(groups, offsets, sizes, instance_id, source_index, source_slot, inverse,
                             draw_group, draw_args, active.sum(axis=-1, dtype=np.int32))
