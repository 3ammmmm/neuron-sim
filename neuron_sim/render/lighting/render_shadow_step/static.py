"""Shared contract for the current-frame opaque shadow pass."""

from typing import NamedTuple

import numpy as np

from neuron_sim.rigid.core.camlight import static as camlight
from neuron_sim.render.core.raster import static as raster
from neuron_sim.types import Binding, Data

BINDING = Binding(
    segment="render_shadow_step",
    reads=camlight.BINDING.reads + ("geom_xpos", "geom_xmat", "flags", "overflow_count"),
    writes=camlight.BINDING.writes + raster.BINDING.writes,
    calls=("camlight", "raster", "ray"),
)

SPOT, DIRECTIONAL, POINT = 0, 1, 2


class ShadowFrame(NamedTuple):
    """Data writes follow BINDING; shadow outputs are separate from Data.

    For P=(env,camera,row,column), data.raster_geomid[P] owns the surface.
    Positive finite axial depth along camera -Z gives position[P,3] in world
    space, zero for invalid pixels. light_id[L] indexes model and camlight.
    All three query outputs have shape (*P,L). Only non-owner hits with
    0 < world ray distance < source distance (infinite for directional)
    block. No blocker gives (-1,-1); invalid or inactive is not visible.
    """

    data: Data
    light_id: np.ndarray
    position: np.ndarray
    valid: np.ndarray
    visibility: np.ndarray
    ray_dist: np.ndarray
    ray_geomid: np.ndarray


def light_ids(model, selection=None):
    """Preserve requested model IDs and order, including inactive slots."""
    ids = np.arange(model.nlight, dtype=np.int32) if selection is None else np.asarray(selection)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('light_id must be a vector of integer model indices')
    if np.any((ids < 0) | (ids >= model.nlight)):
        raise ValueError('light_id out of range')
    ids = ids.astype(np.int32, copy=True)
    if not np.all(np.isin(model.light_type[ids], (SPOT, DIRECTIONAL, POINT))):
        raise NotImplementedError('unsupported light_type for shadow query')
    return ids
