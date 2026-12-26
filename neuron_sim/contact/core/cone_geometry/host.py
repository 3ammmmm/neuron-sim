"""Attach explicit cone declarations to box carriers without changing body inertia."""

from dataclasses import replace

import numpy as np

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import declared_cones
from neuron_sim.contact.core.cone_geometry.static import Cone, dispatch
from neuron_sim.types import GeomType

__all__ = ['Cone', 'attach', 'put_model']


def _declared(model):
    """The cones of the MJCF numeric neuron_sim_cones as a list of Cone; empty without the numeric.

    Each row is a (box geom ID, signed axis) pair. The carrier must already bound the cone: its two radial
    extents are the cone radius and its extent along the axis is half the cone height. The numeric names
    MJCF geom IDs; on a model with decomposed meshes ``declared_cones`` maps them to piece IDs.
    """
    declared = declared_cones(model)
    if declared is None:
        return []
    cones = []
    for geom, axis in declared:
        geom, axis = int(geom), int(axis)
        if not 0 <= geom < model.ngeom or not 1 <= abs(axis) <= 3:
            raise ValueError('invalid cone geom or axis')
        radius, other, half = np.roll(model.geom_size[geom], -abs(axis))
        if radius != other:
            raise ValueError('cone carrier needs equal radial extents')
        cones.append(Cone(geom, radius, 2 * half, axis))
    return cones


def declared_pairs(model):
    """MJCF numeric neuron_sim_cones: repeated (box geom ID, signed axis) pairs.

    The carrier must already bound the cone so public Sim's original broadphase
    and height-field window use the same extents as the attached snapshot.
    """
    cones = _declared(model)
    if not cones:
        return None, ()
    return dispatch(_attach(model, cones))


def put_model(source, cones):
    return attach(loader.put_model(source), cones)


def attach(model, cones):
    """Return a fresh snapshot. Geom IDs, poses, masks, pair materials and layout survive.

    Cone geom IDs are MJCF geom IDs. On a model with decomposed meshes (``geom_source``) each is mapped to
    the ID of the one piece of its source geom; error messages name the MJCF ID.

    Cones the model declares in the MJCF numeric neuron_sim_cones are kept: when the model has no attached
    cones yet, the declared ones are attached first and ``cones`` join them. A cone in ``cones`` that equals
    a declared one (same geom, axis, and radius and height in the model dtype) is that cone and is skipped.

    Raises
    ------
    ValueError
        A cone names a geom the model declares as another cone, a geom that is out of range, repeated or not
        a box, or has an invalid axis, radius or height.
    """
    cones = [_decomposed(model, cone) for cone in cones]
    if 'cone_axis' not in model.arrays:
        declared = _declared(model)
        if declared:
            by_geom = {cone.geom: cone for cone in declared}
            added, repeated = [], set()
            for cone in cones:
                geom = cone.geom
                if not isinstance(geom, (int, np.integer)) or int(geom) not in by_geom:
                    added.append(cone)
                    continue
                if not _same(model, cone, by_geom[int(geom)]):
                    raise ValueError(f'cone geom {_label(model, geom)} is already declared in the model '
                                     '(numeric neuron_sim_cones)')
                if int(geom) in repeated:
                    raise ValueError(f'invalid or duplicate cone geom {_label(model, geom)}')
                repeated.add(int(geom))
            cones = declared + added
    return _attach(model, cones)


def _decomposed(model, cone):
    """``cone`` with its MJCF geom ID replaced by the ID of its one piece on a model with decomposed meshes."""
    geom = cone.geom
    if 'geom_source' not in model.arrays or not isinstance(geom, (int, np.integer)):
        return cone
    pieces = np.flatnonzero(np.asarray(model.geom_source) == geom) if 0 <= geom < int(model.nsourcegeom) else ()
    if len(pieces) != 1:
        raise ValueError(f'invalid or duplicate cone geom {geom}')
    return replace(cone, geom=int(pieces[0]))


def _label(model, geom):
    """The MJCF ID of model geom ``geom`` for error messages: its source geom on a model with decomposed meshes."""
    if 'geom_source' in model.arrays and isinstance(geom, (int, np.integer)) and 0 <= geom < model.ngeom:
        return int(model.geom_source[geom])
    return geom


def _same(model, cone, declared):
    """True when ``cone`` repeats the ``declared`` cone: same axis, radius and height in the model dtype."""
    try:
        sizes = np.asarray((cone.radius, cone.height), model.dtype)
    except (TypeError, ValueError):
        return False
    return cone.axis == declared.axis and np.array_equal(sizes, np.asarray((declared.radius, declared.height),
                                                                           model.dtype))


def _attach(model, cones):
    """Attach ``cones`` as given, on top of any attached cone_axis and cone_size; see :func:`attach`."""
    arrays = dict(model.arrays)
    axes = arrays.get('cone_axis', np.zeros(model.ngeom, np.int32)).copy()
    sizes = arrays.get('cone_size', np.zeros((model.ngeom, 2), model.dtype)).copy()
    for key in ('geom_size', 'geom_rbound', 'geom_aabb'):
        arrays[key] = arrays[key].copy()
    for cone in cones:
        geom = cone.geom
        if not isinstance(geom, (int, np.integer)) or not 0 <= geom < model.ngeom or axes[geom]:
            raise ValueError(f'invalid or duplicate cone geom {_label(model, geom)}')
        if model.geom_type[geom] != GeomType.BOX:
            raise ValueError('cone carrier must be a box')
        if cone.axis not in (-3, -2, -1, 1, 2, 3):
            raise ValueError('expected signed cone axis ±1, ±2 or ±3')
        axes[geom] = cone.axis
        sizes[geom] = cone.radius, cone.height
        if not np.all(np.isfinite(sizes[geom]) & (sizes[geom] > 0)):
            raise ValueError('expected finite positive cone radius and height')
        extent = arrays['geom_size'][geom]
        extent[:] = cone.radius
        extent[abs(int(cone.axis)) - 1] = cone.height / 2
        arrays['geom_rbound'][geom] = np.hypot(cone.radius, cone.height / 2)
        arrays['geom_aabb'][geom, :3] = 0
        arrays['geom_aabb'][geom, 3:] = extent
    result = replace(model, arrays=dict(arrays, cone_axis=axes, cone_size=sizes))
    dispatch(result)
    return result
