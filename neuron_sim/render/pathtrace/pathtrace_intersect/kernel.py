"""Nearest hit of batched rays with the path tracing scene, the math in NKI kernels (devices "simulator" and
"trainium").

``intersect`` runs the host composition ``host.trace`` with the device entries of the three stage kernels:
primitive hits, mesh bounds and candidate triangles. Each stage launches its own kernels through
``Kernel.simulate_batch``: in the NKI simulator, or one standalone launch per batch on a NeuronCore inside
``runtime.executor.using('trn')`` (every launch uploads its inputs and downloads its outputs). Between the stages
the host takes the candidate (ray, mesh tile) rows, sends them to the triangle kernel front to back in two passes
(the first row of every ray, then the rows that start no later than its first hit), keeps the nearest triangle of
every ray and computes the mesh normals, texture coordinates and tangents from the scene's tables. Float32 only.
"""

import numpy as np

from neuron_sim.render.pathtrace.pathtrace_intersect.host import IntersectStages, trace
from neuron_sim.render.pathtrace.pathtrace_mesh_bounds import kernel as _mesh_bounds
from neuron_sim.render.pathtrace.pathtrace_primitive_hit import kernel as _primitive_hit
from neuron_sim.render.pathtrace.pathtrace_triangle_hit import kernel as _triangle_hit

_STAGES = IntersectStages(primitive_hit=_primitive_hit.primitive_hit, mesh_bounds=_mesh_bounds.mesh_bounds,
                          triangle_hit=_triangle_hit.triangle_hit)


def intersect(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid):
    """Return the nearest hit of every ray as a float32 ``Hit``, the stage math in the kernels.

    Same arguments, rules and result as the reference ``intersect``. ``geom_xpos``, ``geom_xmat``, ``ray_pnt`` and
    ``ray_vec`` must be float32 (``TypeError`` otherwise); ``t_max`` is cast to float32. Raises the stages'
    ``runtime.conv.CapacityError`` when the scene's primitive table does not fit in SBUF (mesh tiles are tested in
    chunks, so their count is not limited).
    """
    for name, value in (('geom_xpos', geom_xpos), ('geom_xmat', geom_xmat), ('ray_pnt', ray_pnt),
                        ('ray_vec', ray_vec)):
        dtype = np.asarray(value).dtype
        if dtype != np.float32:
            raise TypeError(f'pathtrace_intersect: the kernel takes float32 {name}, got {dtype}')
    return trace(_STAGES, scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)
