# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: cached box/mesh feature order.
"""Cached SAT hull pairs and native polygon features in contact geom order."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.types import Binding, EnableBit, GeomType

STAGES = ('mj_kinematics',)
_CAND = ('cand_dist', 'cand_pos', 'cand_frame')
BINDING = Binding('narrowphase_convex_convex',
                  ('geom_xpos', 'geom_xmat', *_CAND, 'pair_hit', 'flags', 'overflow_count'),
                  (*_CAND, 'contact_dist', 'contact_pos', 'contact_frame', 'contact_geom', 'contact_dim',
                   'contact_includemargin', 'contact_friction', 'contact_solref', 'contact_solreffriction',
                   'contact_solimp', 'contact_cand', 'ncon', 'flags', 'overflow_count'))


@dataclass(frozen=True)
class Features:
    face: np.ndarray
    count: np.ndarray
    normal: np.ndarray
    edge: np.ndarray
    subface: np.ndarray
    directed: bool


def _features(model, geom, hull):
    mesh = model.geom_type[geom] == GeomType.MESH
    if not mesh:
        order = [2, 5, 3, 0, 4, 1]
        polygons = [[7, 6, 4, 5], [2, 3, 1, 0], [2, 6, 7, 3], [1, 5, 4, 0], [3, 7, 5, 1], [6, 2, 0, 4]]
        normals = hull.face_normal[order]
        edges = sorted(hull.edge.tolist(), key=lambda ends: (ends[0] ^ ends[1]), reverse=True)
    else:
        asset = model.geom_dataid[geom]
        graph = model.mesh_graph[model.mesh_graphadr[asset]:]
        count = graph[0]
        vertex = np.full(model.mesh_vertnum[asset], -1, np.int32)
        vertex[graph[2 + count:2 + 2 * count]] = np.arange(count)
        ids = model.mesh_polyadr[asset] + np.arange(model.mesh_polynum[asset])
        if not ids.size:
            return None
        polygons = [vertex[model.mesh_polyvert[model.mesh_polyvertadr[idx] + np.arange(model.mesh_polyvertnum[idx])]]
                    for idx in ids]
        normals = model.mesh_polynormal[ids]
        edges = [(start, end) for polygon in polygons for start, end in zip(polygon, np.roll(polygon, 1), strict=True)]
        polygons = [polygon[::-1] for polygon in polygons]
    counts = np.array(list(map(len, polygons)))
    width = counts.max()
    faces = np.stack([np.pad(poly, (0, width - len(poly)), mode='edge') for poly in polygons])
    incident = defaultdict(set)
    for index, polygon in enumerate(hull.face):
        for vertex in polygon:
            incident[vertex].add(index)
    subfaces = np.zeros((len(hull.face), len(faces)), bool)
    for index, polygon in enumerate(polygons):
        subfaces[list(set.intersection(*(incident[vertex] for vertex in polygon))), index] = True
    return Features(faces, counts, normals, np.asarray(edges), subfaces, mesh)


def _build(model):
    layout = make_contact_layout(model)
    groups = defaultdict(list)
    for family in layout.families:
        if family.name != 'convex_convex':
            continue
        if model.opt.enableflags & EnableBit.SPECULATIVE:
            raise NotImplementedError('convex_convex: speculative collision detection')
        convex = make_convex(model)
        for index, (first, second) in enumerate(layout.pair_geom[family.pairs]):
            left, right = convex.geom_convex[[first, second]]
            if min(left, right) < 0:
                raise NotImplementedError('convex_convex requires convex hull graphs')
            groups[left, right].append((first, second, family.slots.start + 4 * index))
    result = []
    features = {}
    for (left, right), pairs in groups.items():
        first, second, start = np.asarray(pairs).T
        for row, geom in ((left, first[0]), (right, second[0])):
            if row not in features:
                features[row] = _features(model, geom, convex.hulls[row])
        result.append((first, second, start[:, None] + np.arange(4), convex.hulls[left], convex.hulls[right],
                       features[left], features[right],
                       make_contact_params(model).margin[start]))
    return tuple(result)


def tables(model):
    return model.cache((BINDING.segment, 'tables'), lambda: _build(model))
