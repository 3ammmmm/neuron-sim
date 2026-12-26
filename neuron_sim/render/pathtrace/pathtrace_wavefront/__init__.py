"""Wavefront stages of the resident path tracer: camera rays, fused intersection, hit setup, shadows and cutouts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name='pathtrace_wavefront',
    summary='Camera rays, a fused primitive and mesh intersection, hit setup, shadow-ray tests and alpha cutout '
            're-traces of the path tracer, one ray per lane in the resident lane layout.',
    reference=('camera', 'intersect', 'hit', 'shadow', 'visible', 'cutout_step', 'merge'),
    kernel=('build', 'execute_ops', 'emit_camera', 'emit_intersect', 'emit_hit', 'emit_shadow', 'emit_visible',
            'emit_cutout', 'emit_merge', 'pose_tables', 'camera', 'intersect', 'hit', 'shadow', 'visible',
            'cutout_step', 'merge'),
    static=('CAMERA', 'INTERSECT', 'HIT', 'SHADOW', 'VISIBLE', 'CUTOUT', 'MERGE', 'RESIDENT_TILES'),
    host=(),
    device_entry='intersect',
    reference_entry='intersect',
    entries=(('camera', 'camera', 'Camera rays of pixels and the start of their path state.'),
             ('hit', 'hit', 'Position, found flag, outgoing direction and axial depth of hits.'),
             ('shadow', 'shadow', 'Which lanes trace a shadow ray.'),
             ('visible', 'visible', 'Which shadow rays reach their light.'),
             ('cutout_step', 'cutout_step', 'Move rays whose hit is cut out past that hit.'),
             ('merge', 'merge', 'Merge re-traced hits into the lanes whose hit was cut out.')),
    status='reference',
    internal=True,
)
