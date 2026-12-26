# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: batched site rays and cutoff.
"""Site range observations and independent, non-mutating scan queries."""

import numpy as np

from neuron_sim.sensors.core.range_scan.static import BINDING as BINDING
from neuron_sim.sensors.core.range_scan.static import channels
from neuron_sim.render.core.ray import reference as ray


def run(model, data):
    output = data.sensordata.copy()
    previous = None
    for site, address, cutoff, real in sorted(channels(model)):
        if site != previous:
            distance, _ = ray.ray(model, data, data.site_xpos[:, site], data.site_xmat[:, site, :, 2],
                                  bodyexclude=model.site_bodyid[site])
            previous = site
        output[:, address] = np.clip(distance, -cutoff if real else -np.inf, cutoff) if cutoff > 0 else distance
    return data.replace(sensordata=output)


def scan(model, data, pattern, beams=None):
    pattern.validate(model)
    site = pattern.site
    rotation = data.site_xmat[:, site].swapaxes(-2, -1)
    if beams is None:
        beams = np.asarray(pattern.beams, dtype=data.dtype)
    origins = data.site_xpos[:, site, None] + beams[..., :3] @ rotation
    directions = beams[..., 3:] @ rotation
    distances, ids = ray.ray(model, data, origins, directions, bodyexclude=model.site_bodyid[site])
    return np.where(ids < 0, -1., np.clip(distances, pattern.minimum, pattern.maximum)), ids
