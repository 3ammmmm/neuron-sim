"""Static query geometry: convex cores with a spherical offset."""

from dataclasses import dataclass
from operator import index

import numpy as np

from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.plan import StepExtension, declarations
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.types import Binding, GeomType

BINDING = Binding('shape_query', ('geom_xpos', 'geom_xmat', 'start', 'rotation', 'displacement'),
                  ('hit', 'fraction', 'geom', 'point', 'normal', 'overlaps', 'count'))
ITERATIONS = 32
STAGES = ('mj_fwdPosition',)


@dataclass(frozen=True)
class Core:
    vertices: np.ndarray
    radius: float


@dataclass(frozen=True)
class Query:
    ngeom: int
    shape: Core
    targets: tuple[tuple[int, Core | None], ...]


@dataclass(frozen=True, kw_only=True)
class ShapeQuery(StepExtension):
    shape: int
    candidates: tuple[int, ...] | None


def extension(shape, candidates=None):
    """Query the position-stage snapshot without committing any dynamics fields."""
    state = tuple(FieldSpec(name, tail, kind, 'advance', name) for name, tail, kind in (
        ('start', (3,), 'real'), ('rotation', (3, 3), 'real'), ('displacement', (3,), 'real'),
        ('hit', (), 'bool'), ('fraction', (), 'real'), ('geom', (), 'int'), ('point', (3,), 'real'),
        ('normal', (3,), 'real'), ('overlaps', ('ngeom',), 'int'), ('count', (), 'int')))
    ids = None if candidates is None else tuple(map(index, candidates))
    return ShapeQuery(BINDING, 'advance', state, shape=index(shape), candidates=ids)


def resolve(query):
    if isinstance(query, Query):
        return query
    if 'geom_source' in getattr(query, 'arrays', {}):
        raise NotImplementedError('shape_query step extension on a model with decomposed meshes: its geom IDs '
                                  'are those of the convex pieces; use the shape_query query, which takes and '
                                  'reports source geom IDs')
    for item in declarations(query):
        if isinstance(item, ShapeQuery):
            return prepare(query, item.shape, item.candidates)
    raise ValueError('shape_query requires a template extension')


def prepare(model, shape, candidates=None):
    """Use a model geom as the moving template, never as its own target.

    Supported shapes are spheres, capsules, boxes and convex meshes; planes are supported as targets only.
    With ``candidates=None`` every other geom of a supported type is a target and the rest (ellipsoids,
    cylinders, height fields, SDF geoms) are left out, so their ``overlaps`` entry stays -1. A geom of an
    unsupported type that is named in ``candidates``, or used as ``shape``, raises ``ValueError``.
    """
    def core(geom):
        if not 0 <= geom < model.ngeom:
            raise IndexError(geom)
        kind = model.geom_type[geom]
        size = model.geom_size[geom]
        if kind == GeomType.PLANE:
            return None
        if kind == GeomType.SPHERE:
            return Core(np.zeros((1, 3), model.dtype), size[0])
        if kind == GeomType.CAPSULE:
            return Core(np.array([[0, 0, -size[1]], [0, 0, size[1]]], model.dtype), size[0])
        if kind in (GeomType.BOX, GeomType.MESH):
            tables = make_convex(model)
            hull = tables.geom_convex[geom]
            if hull >= 0:
                return Core(tables.hulls[hull].vert, 0.)
        raise ValueError(f'geom {geom} has no supported convex core')

    shape = index(shape)
    moving = core(shape)
    if moving is None:
        raise ValueError('cannot sweep a plane')
    if candidates is None:
        ids = [geom for geom in range(model.ngeom) if _supported(model, geom)]
    else:
        ids = candidates
    return Query(model.ngeom, moving, tuple((geom, core(geom)) for geom in sorted(set(map(index, ids)) - {shape})))


def _supported(model, geom):
    """Whether ``geom`` has a convex core the sweep can use (a plane counts as a target)."""
    kind = model.geom_type[geom]
    if kind in (GeomType.PLANE, GeomType.SPHERE, GeomType.CAPSULE):
        return True
    if kind in (GeomType.BOX, GeomType.MESH):
        return make_convex(model).geom_convex[geom] >= 0
    return False
