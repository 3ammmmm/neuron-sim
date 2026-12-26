"""Binds the simulation's body poses to render_deformed_mesh: one deforming mesh per environment, placed by an
instance table on the bodies (render_instances); its vertices are given or blended from a bind mesh by
render_morph_targets."""

from collections.abc import Mapping

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import render_instances as wiring_render_instances


def run(xpos, xmat, sim, device, *, tri, bodyid, local_pos, local_mat, scale, local=None, morph=None,
        visible=None):
    """``RenderDeformedMesh`` of the mesh ``tri`` (T,3) at the current body poses of every environment.

    Instances: ``bodyid`` (I,) (-1 for a world-fixed instance), ``local_pos`` (I,3), ``local_mat`` (I,3,3),
    ``scale`` (I,3) and optional ``visible`` (I,) or (E,I) are render_instances' table; its world transforms
    (E,I,4,4) and visibility place the mesh. Vertices: ``local`` (V,3) or (E,V,3), or ``morph``, the tables of
    render_morph_targets (``position``, ``normal``, ``targetid``, ``vertid``, ``dpos``, optional ``dnormal``)
    with ``weight`` (E,T), one weight row per environment: the blended bind positions. Floats are cast to the
    simulation's precision. On ``"reference"`` the NumPy references run; on a device the kernels.
    """
    if (local is None) == (morph is None):
        raise ValueError('render_deformed_mesh: give local vertices or morph tables, not both')
    dtype, nenv = xpos.dtype, len(xpos)
    count = len(np.asarray(bodyid))
    placed = wiring_render_instances.run(xpos, xmat, sim, device, bodyid=bodyid, local_pos=local_pos,
                                         local_mat=local_mat, scale=scale,
                                         instance_id=np.arange(count, dtype=np.int32), visible=visible)
    if morph is None:
        local = np.asarray(local, dtype)
        local = np.ascontiguousarray(np.broadcast_to(local, (nenv, *local.shape[-2:])))
    else:
        local = _morphed(device, dtype, **morph)
    return ops.run('render_deformed_mesh', local, np.asarray(tri, np.int32),
                   np.ascontiguousarray(placed.world, dtype), np.ascontiguousarray(placed.visible, bool),
                   device=device)


def _morphed(device, dtype, *, position, normal, targetid, vertid, dpos, weight, dnormal=None):
    """Bind positions (E,V,3) blended by render_morph_targets with the weights (E,T) of each environment."""
    weight = np.asarray(weight, dtype)
    if weight.ndim != 2:
        raise ValueError('render_deformed_mesh: morph weight is (E,T), one row per environment')
    if dnormal is not None:
        dnormal = np.asarray(dnormal, dtype)
    result = ops.run('render_morph_targets', np.asarray(position, dtype), np.asarray(normal, dtype),
                     np.asarray(targetid), np.asarray(vertid), np.asarray(dpos, dtype),
                     np.ascontiguousarray(weight[:, None]), dnormal, device=device)
    blended = result['position'] if isinstance(result, Mapping) else result.position
    return np.ascontiguousarray(blended[:, 0])
