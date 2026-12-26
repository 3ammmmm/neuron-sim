"""Nearest hit of batched rays with the primitives and meshes of the path tracing scene."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name='pathtrace_intersect',
    summary='Nearest hit of batched rays with every visible primitive and mesh of the path tracing scene: '
            'distance, geom id, face, geometric and shading normals, texture coordinates and tangent; mesh '
            'candidates are tested front to back.',
    reference=('intersect',),
    kernel=('intersect',),
    static=('Hit',),
    host=('IntersectStages', 'trace'),
    device_entry='intersect',
    reference_entry='intersect',
    status='reference',
    internal=True,
)
