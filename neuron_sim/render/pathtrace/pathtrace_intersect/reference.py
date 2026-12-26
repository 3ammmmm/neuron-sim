"""Nearest hit of batched rays with the path tracing scene, in NumPy on the host (device "reference").

``intersect`` runs the host composition ``host.trace`` with the reference functions of the three stages: the
analytic primitives, the two-level mesh bounds (mesh box, then tile boxes, as a list of candidate rows) and the
candidate triangles, tested front to back in two passes. See ``host`` for the steps and the tie rules. Float32 and
float64 rays are accepted; the result has their dtype.
"""

from neuron_sim.render.pathtrace.pathtrace_intersect.host import IntersectStages, trace
from neuron_sim.render.pathtrace.pathtrace_mesh_bounds.reference import mesh_bounds
from neuron_sim.render.pathtrace.pathtrace_primitive_hit.reference import primitive_hit
from neuron_sim.render.pathtrace.pathtrace_triangle_hit.reference import triangle_hit

_STAGES = IntersectStages(primitive_hit=primitive_hit, mesh_bounds=mesh_bounds, triangle_hit=triangle_hit)


def intersect(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid):
    """Return the nearest hit of every ray as a ``Hit``, every stage in NumPy on the host.

    scene      the ``pathtrace_scene`` ``Scene``.
    geom_xpos  (nenv, ngeom, 3) geom positions; geom_xmat (nenv, ngeom, 3, 3) or (nenv, ngeom, 9) rotations.
    ray_pnt    (nenv, nray, 3) origins; ray_vec (nenv, nray, 3) unit directions.
    t_max      (nenv, nray) exclusive limit of the hit distance (``MISS``: unbounded).
    valid      (nenv, nray) bool; invalid lanes return a miss.

    Returns ``t``, ``geomid``, the geometric ``normal``, the ``shading`` normal, raw texture coordinates ``uv``,
    the mesh ``face`` and the ``tangent`` (see ``static.Hit``), in the dtype of the rays. Runs on the host.
    """
    return trace(_STAGES, scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)
