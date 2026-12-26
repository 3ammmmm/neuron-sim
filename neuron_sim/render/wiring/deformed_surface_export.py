"""Binds the simulation's body poses to deformed_surface_export: the triangle list of a bind mesh skinned to the
bodies (render_skinning), with smooth normals and tangent frames."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import render_skinning as wiring_render_skinning


def run(sim, device, xpos, xmat, *, bodyid, inverse_bind, position, normal, jointid, weight, tri, smoothing_group,
        uv, seam):
    """``DeformedSurfaceExport`` of a bind mesh skinned to the current body poses of every environment.

    ``bodyid``, ``inverse_bind``, ``position``, ``normal``, ``jointid`` and ``weight`` are render_skinning's bind
    mesh; its skinned vertices (E,V,3) are the deforming nodes. ``tri`` (T,3), ``smoothing_group`` (T,) or (T,3),
    ``uv`` (T,3,2) and ``seam`` (T,3) are deformed_surface_export's static surface; ``uv`` is cast to the
    precision of the skinned vertices.
    """
    skinned = wiring_render_skinning.run(sim, device, xpos, xmat, bodyid, inverse_bind, position, normal, jointid,
                                         weight)
    nodes = np.ascontiguousarray(skinned.position)
    return ops.run('deformed_surface_export', nodes, np.asarray(tri), np.asarray(smoothing_group),
                   np.asarray(uv, nodes.dtype), np.asarray(seam), device=device)
