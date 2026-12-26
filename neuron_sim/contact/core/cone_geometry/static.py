"""Analytic cones occupy existing box layout slots, not faceted collision meshes."""

from dataclasses import dataclass

from neuron_sim.runtime.layout_contact import hfield_window, make_contact_layout
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.types import Binding, GeomType

_CAND = ('cand_dist', 'cand_pos', 'cand_frame')
BINDING = Binding('narrowphase_cone', ('geom_xpos', 'geom_xmat', *_CAND), _CAND)


@dataclass(frozen=True)
class Cone:
    """An analytic cone carried by a box geom; its origin is at mid-height.

    Parameters
    ----------
    geom : int
        Id of the box geom that carries the cone; its size and bounds are replaced by the cone's. This is
        the MJCF geom id, also on a Sim built with ``ns.contact.Options(nonconvex=True)``.
    radius : float
        Base radius, finite and positive.
    height : float
        Height from base to apex, finite and positive.
    axis : int, optional
        Signed local axis ±1, ±2 or ±3 (x, y, z) that points from base to apex (default 3).
    """

    geom: int
    radius: float
    height: float
    axis: int = 3


@dataclass(frozen=True)
class Pair:
    """One cone pair. Against a height field, ``window`` is the prism window and ``bound`` the cone's bounding
    radius it was sized from; the search extent must use the same ``bound``. The model a declared cone runs
    on still carries the larger box radius, so it cannot be read from there."""

    cone: Cone
    other: int
    kind: GeomType
    sign: int
    slots: slice
    geometry: object = None
    window: tuple = ()
    bound: object = None


def _build(model):
    layout = make_contact_layout(model)
    ordinary, pairs = set(), []
    for entries in layout.candidates.values():
        for index, start, width in entries:
            first, second = map(int, layout.pair_geom[index])
            if not (model.cone_axis[first] or model.cone_axis[second]):
                ordinary.add(layout.families[layout.pair_family[index]].name)
                continue
            geom, other = (first, second) if model.cone_axis[first] else (second, first)
            kind = GeomType(model.geom_type[other])
            if model.cone_axis[other] or kind not in (GeomType.PLANE, GeomType.SPHERE, GeomType.CAPSULE,
                                                      GeomType.BOX, GeomType.MESH, GeomType.HFIELD):
                raise NotImplementedError(f'unsupported cone pair {first}, {second}')
            cone = Cone(geom, *model.cone_size[geom], int(model.cone_axis[geom]))
            geometry, window, bound = None, (), None
            if kind in (GeomType.BOX, GeomType.MESH):
                tables = make_convex(model)
                hull = tables.geom_convex[other]
                if hull < 0:
                    raise ValueError(f'no hull for geom {other}')
                geometry = tables.hulls[hull]
            elif kind == GeomType.HFIELD:
                geometry = make_convex(model).hfields[model.geom_dataid[other]]
                window = hfield_window(model, other, geom, layout.pair_id[index])
                bound = model.geom_rbound[geom]
            pairs.append(Pair(cone, other, kind, 1 if first == geom else -1, slice(start, start + width),
                              geometry, window, bound))
    return frozenset(ordinary), tuple(pairs)


def dispatch(model):
    if 'cone_axis' in model.arrays:
        return model.cache(('cone', 'pairs'), lambda: _build(model))
    if not model.nnumeric:
        return None, ()
    from neuron_sim.contact.core.cone_geometry.host import declared_pairs

    return model.cache(('cone', 'pairs'), lambda: declared_pairs(model))
