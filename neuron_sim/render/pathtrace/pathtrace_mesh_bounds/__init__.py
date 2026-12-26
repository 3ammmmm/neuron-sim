"""Two-level bounding-box tests of rays against the meshes of the path tracing scene, in mesh frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name='pathtrace_mesh_bounds',
    summary='Rays in the frame of every mesh geom, tested against each mesh bounding box and then against the '
            'bounding boxes of its face tiles; gives a flat list of (environment, ray, tile) candidate rows, '
            'front to back per ray, with entry distances and local rays.',
    reference=('mesh_bounds',),
    kernel=('build', 'emit', 'mesh_bounds'),
    static=('BINDING', 'MeshBounds'),
    host=(),
    device_entry='mesh_bounds',
    reference_entry='mesh_bounds',
    status='reference',
    internal=True,
)
