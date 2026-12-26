"""Nearest hit of candidate rays with the triangles of one mesh tile each, in the mesh frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name='pathtrace_triangle_hit',
    summary='Nearest triangle hit of candidate (ray, mesh tile) rows: distance, global face index and barycentric '
            'weights, the tile faces tested together on the tensor engine; a constant-table form for fused kernels.',
    reference=('triangle_hit',),
    kernel=('build', 'emit', 'emit_table', 'execute_ops', 'triangle_hit'),
    static=('BINDING', 'TriangleHit'),
    host=(),
    device_entry='triangle_hit',
    reference_entry='triangle_hit',
    status='reference',
    internal=True,
)
