"""Nearest hit of batched rays with the analytic primitives (plane, sphere, capsule, ellipsoid, cylinder, box)."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name='pathtrace_primitive_hit',
    summary='Nearest hit of batched rays with the visible plane, sphere, capsule, ellipsoid, cylinder and box '
            'geoms: distance, geom id, outward world normal and plane coordinates.',
    reference=('primitive_hit',),
    kernel=('build', 'emit', 'primitive_hit'),
    static=('BINDING', 'PrimitiveHit'),
    host=(),
    device_entry='primitive_hit',
    reference_entry='primitive_hit',
    status='reference',
    internal=True,
)
