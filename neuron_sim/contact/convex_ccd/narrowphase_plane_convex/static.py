# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_convex.py (MuJoCo 4.1.0).
# Changes: cached C support polygons.
"""Group plane pairs by convex data and tabulate the C incident-face quadrilaterals."""

import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.types import Binding, EnableBit, GeomType

STAGES = ('mj_kinematics',)
_CANDIDATES = ('cand_dist', 'cand_pos', 'cand_frame')
BINDING = Binding('narrowphase_plane_convex',
                  ('geom_xpos', 'geom_xmat', *_CANDIDATES, 'pair_hit', 'flags', 'overflow_count'),
                  (*_CANDIDATES, 'contact_dist', 'contact_pos', 'contact_frame', 'contact_cand', 'contact_geom',
                   'contact_dim', 'contact_includemargin', 'contact_friction', 'contact_solref',
                   'contact_solreffriction', 'contact_solimp', 'ncon', 'flags', 'overflow_count'))
BOX_CORNER_ORDER = (0, 4, 2, 6, 1, 5, 3, 7)


def _quad(vertices, polygon, anchor):
    """Build integer vertex IDs using C's double area predicate on stored mesh floats."""
    polygon = np.roll(polygon, -np.flatnonzero(polygon == anchor)[0])
    count = len(polygon)
    indices = np.arange(4) % count
    if count > 4:
        points = vertices[polygon].astype(np.float64, copy=False)

        def area(indices):
            first, second, third, fourth = points[indices]
            return np.linalg.norm(np.cross(first - third, second - fourth))

        best = area(indices)
        while True:
            for axis in (3, 2, 1):
                while True:
                    trial = indices.copy()
                    trial[axis] = (trial[axis] + 1) % count
                    value = area(trial)
                    if value <= best:
                        if axis == 3:
                            return polygon[indices]
                        break
                    indices, best = trial, value
                    if axis == 3:
                        break
    return polygon[indices]


def _face_axis(vertices, polygon):
    """Newell direction for model-only comparisons of almost coplanar faces."""
    points = vertices[polygon].astype(np.float64)
    points -= points[0].copy()
    normal = np.cross(points, np.roll(points, -1, axis=0)).sum(axis=0)
    return normal / np.linalg.norm(normal)


def _mesh(model, asset):
    start, count = model.mesh_vertadr[asset], model.mesh_vertnum[asset]
    vertices = model.mesh_vert[start:start + count]
    degrees = model.mesh_polymapnum[start:start + count]
    shape = (count, max(1, degrees.max()))
    normals = np.zeros((*shape, 3), model.dtype)
    quads = np.broadcast_to(np.arange(count)[:, None, None], (*shape, 4)).copy()
    bisectors, axes = [], {}
    for vertex, degree in enumerate(degrees):
        incident = model.mesh_polymapadr[start + vertex]
        faces = model.mesh_polymap[incident:incident + degree] + model.mesh_polyadr[asset]
        for slot, face in enumerate(faces):
            offset = model.mesh_polyvertadr[face]
            polygon = model.mesh_polyvert[offset:offset + model.mesh_polyvertnum[face]]
            normals[vertex, slot] = model.mesh_polynormal[face]
            quads[vertex, slot] = _quad(vertices, polygon, vertex)
            if model.dtype == np.float32:
                if face not in axes:
                    axes[face] = _face_axis(vertices, polygon)
                delta = normals[vertex, slot] - normals[vertex, :slot]
                squared = np.sum(delta * delta, axis=-1)
                for other in np.flatnonzero((0 < squared) & (squared < np.finfo(model.dtype).eps)):
                    axis = (axes[face] - axes[faces[other]]).astype(model.dtype)
                    if axis @ delta[other] > 0:
                        bisectors.append((vertex, other, slot, axis))
    graph = None
    if count >= 10 and model.mesh_graphadr[asset] >= 0:
        data = model.mesh_graph[model.mesh_graphadr[asset]:]
        size = data[0]
        ids = data[2 + size:2 + 2 * size]
        edges = data[2 + 2 * size:]
        rows = []
        for offset in data[2:2 + size]:
            row = edges[offset:]
            rows.append(row[:np.flatnonzero(row < 0)[0]])
        neighbors = np.broadcast_to(np.arange(size)[:, None], (size, 1 + max(map(len, rows)))).copy()
        for index, row in enumerate(rows):
            neighbors[index, 1:1 + len(row)] = row
        graph = ids, neighbors, model.mesh_extrema.reshape(-1, 27)[asset]
    return vertices, (degrees, normals, quads, graph, bisectors)


def _build(model):
    layout = make_contact_layout(model)
    family = next((family for family in layout.families if family.name == 'plane_convex'), None)
    if family is None:
        return ()
    for flag in (EnableBit.SPECULATIVE, EnableBit.OVERRIDE):
        if model.opt.enableflags & flag:
            raise NotImplementedError(f'plane_convex: {flag.name} contact option')
    convex = make_convex(model)
    params = make_contact_params(model)
    plane, solid = layout.pair_geom[family.pairs].T
    hulls = convex.geom_convex[solid]
    groups = []
    for hull in np.unique(hulls):
        rows = np.flatnonzero(hulls == hull)
        geom = solid[rows[0]]
        if model.geom_type[geom] == GeomType.BOX:
            vertices, mesh = convex.hulls[hull].vert, None
        elif model.geom_type[geom] == GeomType.MESH and hull >= 0:
            vertices, mesh = _mesh(model, model.geom_dataid[geom])
        else:
            raise NotImplementedError(f'plane_convex: no convex hull for geom {geom}')
        slots = family.slots.start + 4 * rows[:, None] + np.arange(4)
        first = slots[:, :1]
        bound = params.margin[first] + params.gap[first]
        duplicate = np.maximum(1, params.includemargin[first])
        groups.append((plane[rows], solid[rows], slots, vertices, mesh, bound, duplicate))
    return tuple(groups)


def tables(model):
    return model.cache(('plane_convex', 'tables'), lambda: _build(model))
