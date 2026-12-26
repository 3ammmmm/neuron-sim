"""Camera and light layer selection in original instance order."""

from typing import NamedTuple

import numpy as np


class InstanceSet(NamedTuple):
    mask: np.ndarray
    instance_id: np.ndarray
    source_offset: np.ndarray
    count: np.ndarray


class RenderLightLinks(NamedTuple):
    visible: InstanceSet
    receivers: InstanceSet
    casters: InstanceSet


def _pack(mask, ids):
    count = mask.sum(axis=-1, dtype=np.int32)
    packed = np.full(mask.shape, -1, np.int32)
    offset = np.full_like(packed, -1)
    env, _, source = np.nonzero(mask)
    occupied = np.arange(mask.shape[-1]) < count[..., None]
    packed[occupied] = ids[env, source]
    offset[occupied] = source
    return InstanceSet(mask, packed, offset, count)


def render_light_links(
    instance_id, instance_layer, camera_layer, light_layer, cast_shadow, receive_light,
    *, enabled=True, light_active=True, camera_visible=True,
):
    """Build independent camera (E,C,I) and light (E,L,I) sets.

    instance_id is a nonnegative int32 table (E,I). Instance layers and
    switches broadcast to (E,I); camera and light layer bitmasks are (C,)
    and (L,) or batched. light_active broadcasts to (E,L). camera_visible
    optionally supplies render_visibility.visible in original source order.

    Each mask indexes the input table. Left-packed IDs and zero-based offsets
    within each environment follow source order, with -1 after count. For a
    camera's direct lighting, intersect visible and receiver masks by source;
    neither light set depends on the camera or the other light switch.
    """
    ids = np.asarray(instance_id, dtype=np.int32)
    nenv, _ = ids.shape
    layers = np.broadcast_to(np.asarray(instance_layer, np.uint64), ids.shape)[:, None, :]

    def switch(value):
        return np.broadcast_to(np.asarray(value, bool), ids.shape)[:, None, :]

    active = switch(enabled)

    def select(group_layer):
        groups = np.asarray(group_layer, np.uint64)
        groups = np.broadcast_to(groups, (nenv, groups.shape[-1]))
        return active & ((layers & groups[..., None]) != 0)

    visible = select(camera_layer)
    visible &= np.broadcast_to(np.asarray(camera_visible, bool), visible.shape)
    linked = select(light_layer)
    linked &= np.broadcast_to(np.asarray(light_active, bool), linked.shape[:2])[..., None]
    receivers = linked & switch(receive_light)
    casters = linked & switch(cast_shadow)
    return RenderLightLinks(_pack(visible, ids), _pack(receivers, ids), _pack(casters, ids))
