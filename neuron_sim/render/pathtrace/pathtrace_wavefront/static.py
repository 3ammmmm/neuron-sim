"""Bindings of the wavefront stages of the resident path tracer.

Every stage works on one ray per lane in the lane layout of ``pathtrace_device.static.Lanes``: per-lane fields are
``(1, width)`` tiles (flags as 0/1 floats, geom ids as floats with -1 for none), per-environment tables
(camera poses, primitive and mesh poses) are ``(rows, cols)`` tables shared by the 128 lanes of a group.

CAMERA     camera rays of the lanes' pixels and the start of the path state.
           pixel (1, 3) = (column, row, camera) as floats; valid (1, 1); u (1, 4) camera uniforms;
           cam_xpos (ncam, 3), cam_xmat (ncam, 9) per environment.
           origin, direction (1, 3); alive (1, 1); throughput (1, 3) = 1, radiance (1, 3) = 0, pdf (1, 1) = 0,
           delta (1, 1) = 1 on alive lanes; forward (1, 3) the camera's forward axis ``-cam_xmat[:, 2]``.
INTERSECT  nearest hit of every lane's ray with the visible primitives and mesh tiles, in one kernel.
           prim_xpos (P, 3), prim_xmat (P, 9) of the visible primitives in ``Scene.primitives`` order and
           mesh_xpos (M, 3), mesh_xmat (M, 9) of ``Scene.mesh_geoms`` per environment (P, M at least 1);
           origin, direction (1, 3); t_max (1, 1); valid (1, 1).
           t (1, 1) (``MISS`` for none), geomid (1, 1) (-1 for none), normal, shading (1, 3), uv (1, 2),
           tangent (1, 4) (unit tangent, then the texture handedness ``w``: the face's on mesh hits, +1 on other
           hits, 0 on misses), as ``pathtrace_intersect.static.Hit``.
HIT        position, found, outgoing direction and axial depth of a hit.
SHADOW     which lanes trace a shadow ray: ``found & castshadow & pdf > 0``.
VISIBLE    which shadow rays reach their light: ``!castshadow | t >= distance``.
CUTOUT     move cut lanes past their hit: ``origin + (t + eps) direction``, ``t_max - (t + eps)``,
           ``travelled + (t + eps)``.
MERGE      replace the hit of cut lanes by the re-traced one, ``t = travelled + t_new`` (``MISS`` stays ``MISS``);
           tangent, tangent_new and tangent_out are (1, 4) like the intersection's.

``RESIDENT_TILES`` is the most mesh instance tiles the fused intersection sweeps; larger scenes render with
``PathTrace(resident=False)``.
"""

from neuron_sim.types import Binding

CAMERA = Binding('pathtrace_camera', ('pixel', 'valid', 'u', 'cam_xpos', 'cam_xmat'),
                 ('origin', 'direction', 'alive', 'throughput', 'radiance', 'pdf', 'delta', 'forward'))
INTERSECT = Binding('pathtrace_trace', ('prim_xpos', 'prim_xmat', 'mesh_xpos', 'mesh_xmat', 'origin', 'direction',
                                        't_max', 'valid'),
                    ('t', 'geomid', 'normal', 'shading', 'uv', 'tangent'))
HIT = Binding('pathtrace_hit', ('origin', 'direction', 't', 'geomid', 'alive', 'forward'),
              ('position', 'found', 'wo', 'depth'))
SHADOW = Binding('pathtrace_shadow', ('found', 'castshadow', 'pdf'), ('shadow',))
VISIBLE = Binding('pathtrace_visible', ('t', 'distance', 'castshadow'), ('unoccluded',))
CUTOUT = Binding('pathtrace_cutout_step', ('origin', 'direction', 't', 't_max', 'travelled', 'cut'),
                 ('origin_out', 't_max_out', 'travelled_out'))
MERGE = Binding('pathtrace_merge', ('cut', 't', 'geomid', 'normal', 'shading', 'uv', 'tangent', 'travelled', 't_new',
                                    'geomid_new', 'normal_new', 'shading_new', 'uv_new', 'tangent_new'),
                ('t_out', 'geomid_out', 'normal_out', 'shading_out', 'uv_out', 'tangent_out'))

RESIDENT_TILES = 256
