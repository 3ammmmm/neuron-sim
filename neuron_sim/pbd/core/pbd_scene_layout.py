"""Static PBD tables from explicit surface and solid connectivity."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_scene_layout",
    summary="Static PBD distance, area, dihedral and volume tables from explicit triangles and tetrahedra.",
    reference=(),
    kernel=(),
    static=(),
    host=("ConstraintTable", "PBDSceneLayout", "pbd_scene_layout"),
    device_entry=None,
    status="reference",
    internal=False,
)

_FAMILIES = ('distance', 'area', 'dihedral', 'volume')


@dataclass(frozen=True)
class ConstraintTable:
    identity: tuple
    endpoints: np.ndarray
    rest: np.ndarray
    material: np.ndarray
    strength: np.ndarray
    compliance: np.ndarray
    fixed: np.ndarray
    regions: tuple


@dataclass(frozen=True)
class PBDSceneLayout:
    position: np.ndarray
    inv_mass: np.ndarray
    distance: ConstraintTable
    area: ConstraintTable
    dihedral: ConstraintTable
    volume: ConstraintTable

    def mixed_kwargs(self, nenv):
        """Broadcast static constraints for pbd_mixed_step; hinges are not three-point bends."""
        def batch(values):
            return np.broadcast_to(values, (nenv, len(values)))

        def enabled(table):
            return batch(np.ones(len(table.rest), dtype=bool))

        return dict(distance_endpoints=self.distance.endpoints, rest_length=batch(self.distance.rest),
                    distance_valid=enabled(self.distance), volume_endpoints=self.volume.endpoints,
                    rest_volume=batch(self.volume.rest), strength=batch(self.volume.strength),
                    volume_valid=enabled(self.volume), angle_endpoints=np.empty((0, 3), dtype=np.int64),
                    rest_cosine=np.empty((nenv, 0), dtype=self.position.dtype), angle_valid=np.empty((nenv, 0), bool))


def _indices(name, values, shape, limit):
    array = np.asarray(values)
    if array.shape != shape or (array.size and array.dtype.kind not in 'iu'):
        raise ValueError(f'{name}: expected integer array of shape {shape}')
    if np.any(array < 0) or np.any(array >= limit):
        raise ValueError(f'{name}: index out of range')
    return array.astype(np.int64)


def _elements(name, values, width, count):
    array = np.asarray(values)
    if array.shape == (0,):
        return np.empty((0, width), dtype=np.int64)
    rows = _indices(name, array, (array.shape[0] if array.ndim else 0, width), count)
    keys = np.sort(rows, axis=1)
    if np.any(np.diff(keys, axis=1) == 0) or len(np.unique(keys, axis=0)) != len(rows):
        raise ValueError(f'{name}: repeated vertex or duplicate element')
    return rows


def _reference(kind, points):
    start, end, *tips = np.moveaxis(points, 1, 0)
    edge = end - start
    if kind == 'distance':
        return np.hypot.reduce(edge, axis=-1)
    left = tips[0] - start
    if kind == 'volume':
        return np.sum(edge * np.cross(left, tips[1] - start), axis=-1) / 6
    first = np.cross(edge, left)
    if kind == 'area':
        return np.linalg.norm(first, axis=-1) / 2
    second = np.cross(tips[1] - start, edge)
    sine = np.sum(np.cross(first, second) * edge, axis=-1) / np.linalg.norm(edge, axis=-1)
    return np.arctan2(sine, np.sum(first * second, axis=-1))


def pbd_scene_layout(position, inv_mass, triangles=(), tetrahedra=(), *, families=_FAMILIES,
                     triangle_region=None, tetrahedron_region=None, region_material=(0,),
                     materials=((1., 0.),), boundary_edges=(), edge_material=None):
    """Build unbatched constraints. Zero inverse mass fixes a particle.

    Region IDs index region_material, whose entries index (strength, compliance)
    rows. A shared distance needs one material: resolve conflicts explicitly via
    edge_material={(i, j): id}. Boundary edges and region changes stop bending,
    not stretching. Only explicit triangles generate areas and hinges. Adjacent
    faces within a bending patch must wind oppositely along their common edge.
    Identity uses particle IDs, not input slots; tetrahedra keep signed winding.
    """
    selected = set(families)
    if selected.difference(_FAMILIES):
        raise ValueError('unknown constraint family')
    position = np.array(position, copy=True)
    if position.dtype.kind in 'iu':
        position = position.astype(np.float64)
    if position.ndim != 2 or position.shape[1] != 3 or position.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 particle positions (P, 3)')
    count = len(position)
    inv_mass = np.array(inv_mass, dtype=position.dtype, copy=True)
    if not np.isfinite(position).all():
        raise ValueError('expected finite positions')
    if inv_mass.shape != (count,) or not np.isfinite(inv_mass).all() or np.any(inv_mass < 0):
        raise ValueError('expected finite nonnegative inv_mass per particle')
    params = np.asarray(materials, dtype=position.dtype)
    if params.ndim != 2 or params.shape[1] != 2 or not np.isfinite(params).all() or np.any(params < 0):
        raise ValueError('expected finite nonnegative material pairs')
    mapping = _indices('region_material', region_material, (np.size(region_material),), len(params))
    owners = defaultdict(set)
    adjacency = defaultdict(list)

    def elements(name, values, width, regions):
        rows = _elements(name, values, width, count)
        if regions is None:
            regions = np.zeros(len(rows), dtype=np.int64)
        regions = _indices(name + ' region', regions, (len(rows),), len(mapping))
        records = []
        for row, region in zip(rows.tolist(), regions.tolist(), strict=True):
            key = tuple(sorted(row))
            records.append((key, row, mapping[region], (region,)))
            for pair in combinations(key, 2):
                owners[pair].add(region)
            if width == 3:
                for offset in range(3):
                    start, end, tip = row[offset:] + row[:offset]
                    adjacency[tuple(sorted((start, end)))].append((start < end, tip, region))
        return records

    faces = elements('triangles', triangles, 3, triangle_region)
    cells = elements('tetrahedra', tetrahedra, 4, tetrahedron_region)
    incidence = Counter(face for key, *_ in cells for face in combinations(key, 3))
    if any(number > 2 for number in incidence.values()):
        raise ValueError('non-manifold tetrahedral face')
    seams = {tuple(sorted(pair)) for pair in _elements('boundary_edges', boundary_edges, 2, count).tolist()}
    if not seams.issubset(adjacency):
        raise ValueError('boundary edge not on surface')
    overrides = {} if edge_material is None else edge_material
    pairs = _elements('edge_material', list(overrides), 2, count)
    ids = _indices('edge_material', list(overrides.values()), (len(pairs),), len(params))
    resolved = dict(zip(map(tuple, np.sort(pairs, axis=1)), ids, strict=True))
    if not resolved.keys() <= owners.keys():
        raise ValueError('material override for missing edge')

    edges, hinges = [], []
    if 'distance' in selected:
        for pair, regions in owners.items():
            choices = {mapping[region] for region in regions}
            if len(choices) > 1 and pair not in resolved:
                raise ValueError(f'conflicting materials on edge {pair}')
            edges.append((pair, pair, resolved.get(pair, min(choices)), tuple(sorted(regions))))
    for pair, incident in adjacency.items():
        if len(incident) > 2:
            raise ValueError(f'non-manifold surface edge {pair}')
        if len(incident) != 2 or pair in seams or 'dihedral' not in selected:
            continue
        forward, backward = sorted(incident, reverse=True)
        region = forward[2]
        if region != backward[2]:
            continue
        if forward[0] == backward[0]:
            raise ValueError(f'inconsistent winding on edge {pair}')
        tips = (forward[1], backward[1])
        hinges.append((pair + tuple(sorted(tips)), pair + tips, mapping[region], (region,)))

    def table(kind, records, width):
        records.sort()
        endpoints = np.array([row[1] for row in records], dtype=np.int64).reshape(-1, width)
        rest = _reference(kind, position[endpoints])
        if not np.isfinite(rest).all() or (kind != 'dihedral' and np.any(rest == 0)):
            raise ValueError(f'degenerate or nonfinite {kind} geometry')
        if kind not in selected:
            endpoints, rest, records = endpoints[:0], rest[:0], []
        material = np.array([row[2] for row in records], dtype=np.int64)
        strength, compliance = params[material].T
        return ConstraintTable(tuple((kind, *row[0]) for row in records), endpoints, rest, material,
                               strength, compliance, inv_mass[endpoints] == 0, tuple(row[3] for row in records))

    return PBDSceneLayout(position, inv_mass, table('distance', edges, 2), table('area', faces, 3),
                          table('dihedral', hinges, 4), table('volume', cells, 4))
