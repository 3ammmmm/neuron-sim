"""The surface at a path tracing hit: per-geom materials, textures, normal maps, emission and alpha cutouts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name='pathtrace_surface',
    summary='Gather the material, emission and light index of the geom each ray hit, apply its base colour, '
            'emission, roughness, metallic and normal textures, and test alpha cutouts.',
    reference=('texture_coordinates', 'surface', 'alpha', 'cutout'),
    kernel=('build', 'build_cutout', 'emit', 'emit_cutout', 'execute_ops', 'textures', 'surface', 'cutout'),
    static=('BINDING', 'CUTOUT', 'Surface'),
    host=(),
    device_entry='surface',
    reference_entry='surface',
    entries=(('cutout', 'cutout', 'Which hits an alpha cutout lets rays pass through.'),
             ('alpha', None, 'Opacity of every hit: the geom alpha times its alpha texture.')),
    status='reference',
    internal=True,
)
