"""Binds the model's sites and the current body poses to sensor_mount_randomization: per-environment mount errors."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames

NAME = 'sensor_mount_randomization'


def run(site_pos, site_quat, site_bodyid, xpos, xquat, device, *, sites=None, group_samples=None, group_bounds=0,
        sensor_samples=None, sensor_bounds=0, current=None, selected=None, restore=False, sim=None):
    """Draw per-environment mount errors for sensor sites and place the mounts in the world.

    The nominal mounts are the model's ``site_pos`` and ``site_quat`` of ``sites`` (ids or names, one or a list;
    default all), on the bodies that carry them. Errors shared by every site of one body come from ``group_samples``
    ``(nenv, nbody, 6)`` within ``group_bounds`` (per body); errors of each site from
    ``sensor_samples`` ``(nenv, S, 6)`` within ``sensor_bounds``. ``current``, ``selected`` and
    ``restore`` are those of the operator; ``current`` is ``(pos, quat)`` of the previous result.
    Returns ``pos`` and ``quat`` (local, ``(nenv, S, 3/4)``, the next ``current``) and ``world_pos``,
    ``world_quat`` composed with the current ``xpos``, ``xquat``. The shared model is not changed.
    """
    dtype = xpos.dtype
    ids = (np.arange(len(site_pos)) if sites is None
           else np.atleast_1d(_frames.element_ids('site', sites, len(site_pos),
                                                  None if sim is None else sim._model)))
    nominal_pos, nominal_quat = np.asarray(site_pos, dtype)[ids], np.asarray(site_quat, dtype)[ids]
    group_ids = np.asarray(site_bodyid)[ids]
    options = dict(group_samples=None if group_samples is None else np.asarray(group_samples, dtype),
                   group_bounds=group_bounds,
                   sensor_samples=None if sensor_samples is None else np.asarray(sensor_samples, dtype),
                   sensor_bounds=sensor_bounds, selected=selected, restore=restore,
                   current=None if current is None else tuple(np.asarray(part, dtype) for part in current))
    if device == 'reference':
        pos, quat = ops.run(NAME, nominal_pos, nominal_quat, group_ids, device=device, **options)
        world_pos, world_quat = ops.reference(NAME, 'sensor_mount_world')(pos, quat, group_ids, xpos, xquat)
    else:
        data = ops.locate(NAME, 'kernel').prepare(nominal_pos, nominal_quat, group_ids, xpos, xquat, **options)
        kernel = ops.build(NAME, (len(ids), xpos.shape[1]))
        names = kernel.reads if kernel.input_names is None else kernel.input_names
        tiles = ops.launch(kernel, device=device, **{name: getattr(data, name) for name in names})
        local, world = (np.asarray(tiles[name], dtype).reshape(len(xpos), len(ids), 7) for name in ('current', 'world'))
        pos, quat, world_pos, world_quat = local[..., :3], local[..., 3:], world[..., :3], world[..., 3:]
    return {'pos': pos, 'quat': quat, 'world_pos': world_pos, 'world_quat': world_quat}
