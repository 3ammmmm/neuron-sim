"""Binds the model's cameras and lights to render_light_links: layer-linked instance sets for an external renderer."""

import numpy as np

from neuron_sim import ops


def run(ncam, nlight, model_light_active, device, *, instance_id, instance_layer=1, cast_shadow=True,
        receive_light=True, camera_layer=None, light_layer=None, enabled=True, light_active=None,
        camera_visible=True):
    """``render_light_links`` of an external instance table for the model's cameras and lights.

    ``instance_id`` is ``(nenv, ninstance)``. ``camera_layer`` and ``light_layer`` default to one shared bit
    for each of the model's ``ncam`` cameras and ``nlight`` lights, ``light_active`` to the model's
    ``light_active``. ``camera_visible`` may be a ``render_visibility`` mask in original instance order.
    Returns the operator's ``RenderLightLinks``.
    """
    cameras = np.ones(ncam, np.uint64) if camera_layer is None else camera_layer
    lights = np.ones(nlight, np.uint64) if light_layer is None else light_layer
    active = np.asarray(model_light_active, bool) if light_active is None else light_active
    return ops.run('render_light_links', np.asarray(instance_id, np.int32), instance_layer, cameras, lights,
                   cast_shadow, receive_light, enabled=enabled, light_active=active, camera_visible=camera_visible,
                   device=device)
