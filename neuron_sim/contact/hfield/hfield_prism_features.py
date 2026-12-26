"""Face and edge tables of one height-field prism, computed on the device from its six vertices.

A height-field prism has two triangles (bottom and top) and three quads (the sides). The convex
separating-axis query needs, for one prism, its unit face normals, its edges as start and end points,
the normals of the two faces next to each edge, and each edge's unit direction and length. The
whole-field path bakes these tables as constants. A moving window only knows the vertices at run
time, so this emitter builds the same tables in SBUF, on whole (3, n) tiles: one gather per vertex
role, one cross product for all five faces and one normalisation for all nine edges.

The face list and the edge order come from contact/core/mesh.py, the code that builds every hull, so
the tables have the exact layout of the packed constants. Each op emitted here is one that the
resident prism loop accepts in its body.
"""

import numpy as np

from neuron_sim.contact.convex_ccd.convex.kernel import _Work
from neuron_sim.contact.core.mesh import _get_edge_normals
from neuron_sim.contact.hfield.hfield_box_prism import _gather, _unit
from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt

OPERATOR = Operator(
    name="hfield_prism_features",
    summary="Face normals, edges, edge face normals and edge lengths of one height-field prism from its vertices.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)

# Bottom triangle, top triangle, then the three sides, each wound so that its normal points outwards.
_FACES = ((2, 1, 0), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5))


def _topology(faces):
    """Vertex ids of each face normal and the edge table, exactly as mesh._hull orders them."""
    width = max(map(len, faces))
    padded = np.array([np.pad(face, (0, width - len(face)), mode='edge') for face in faces], np.int32)
    edges, ids = _get_edge_normals(padded, np.arange(len(faces))[:, None])
    first, second, last = (tuple(int(vertex) for vertex in padded[:, column]) for column in (0, 1, -1))
    edge_faces = np.ascontiguousarray(ids[..., 0], np.int32)
    for table in (edges, edge_faces):
        table.setflags(write=False)
    return first, second, last, edges, edge_faces


# Face f's normal is the unit cross(p[_SECOND[f]] - p[_FIRST[f]], p[_LAST[f]] - p[_FIRST[f]]).
# Edge e runs from vertex _EDGES[e, 0] to _EDGES[e, 1] and borders faces _EDGE_FACES[e, 0] and [e, 1].
_FIRST, _SECOND, _LAST, _EDGES, _EDGE_FACES = _topology(_FACES)


def emit(work, vertices):
    """Return (normals, edges, edge_normals, units) for the prism whose (3, 6) vertex tile is borrowed.

    vertices: rows x/y/z, columns prism vertices 0-5: the bottom corners 0-2, then the top corners
    3-5 above them, in the corner order of the height-field prism builders.

    normals (3, 5): column f is the outward unit normal of face f.
    edges (6, 9): column e holds the start point of edge e in rows 0-2 and its end point in rows 3-5.
    edge_normals (6, 9): column e holds the normals of the two faces next to edge e, the first in rows
    0-2 and the second in rows 3-5.
    units (4, 9): column e holds the unit direction from start to end in rows 0-2 and the length in row 3.

    These are the layouts of the packed prism tables of narrowphase_hfield_convex. The four tiles are
    whole tiles owned by work. Scratch is released before returning; tiles that work already owned
    are left alive. A face or edge of zero size gives zeros instead of a direction.
    """
    if vertices.shape != (3, 6):
        raise ValueError(f'prism vertices must be a (3, 6) tile, got {vertices.shape}')
    cx = work.cx
    local = _Work(cx)
    op = local.op
    origin = _gather(local, vertices, _FIRST)
    side = op('sub', _gather(local, vertices, _SECOND), origin)
    other = op('sub', _gather(local, vertices, _LAST), origin)
    normals, _ = _unit(local, local.cross(side, other))
    edges, edge_normals = local.temp(6, len(_EDGES)), local.temp(6, len(_EDGES))
    for end in range(2):
        for index, (vertex, face) in enumerate(zip(_EDGES[:, end], _EDGE_FACES[:, end], strict=True)):
            cx.issue('copy', edges.rows(3 * end, 3).cols(index), vertices.cols(int(vertex)))
            cx.issue('copy', edge_normals.rows(3 * end, 3).cols(index), normals.cols(int(face)))
    delta = op('sub', edges.rows(3, 3), edges.rows(0, 3))
    square = local.dot(delta, delta)
    live = op('greater', square, op('fill', square, 0.))
    inverse = local.own(emit_rsqrt(cx, local.choose(live, square, 1.)))
    units = local.temp(4, len(_EDGES))
    for axis in range(3):
        cx.issue('mul', units.rows(axis, 1), delta.rows(axis, 1), inverse)
    cx.issue('mul', units.rows(3, 1), square, inverse)
    results = (normals, edges, edge_normals, units)
    local.keep(*results)
    return tuple(work.own(tile) for tile in results)
