"""Engine model with decomposed collision meshes for ``Options(nonconvex=...)`` (nonconvex_mesh).

``nonconvex_mesh.load`` splits each selected mesh geom into convex pieces and returns the expanded
model with ``geom_source`` (piece to source geom) and ``source_body`` (body of each source geom); the
step plan then assembles contacts with ``nonconvex_contacts`` in place of ``contact_assemble``.

Inside the step ``contact_geom`` holds model (piece) geom ids, as on every other model: the contact
rows, sensors, materials and wrenches index model tables with it. :func:`source_geoms` maps such ids
to the MJCF geom ids where contacts are reported to the user, and :func:`source_bodies` is the body
table those MJCF ids index. The other way, :func:`source_pieces` widens MJCF geoms to all their pieces and
:func:`piece_table` expands a table with one entry per MJCF geom to one entry per piece.
"""

from collections.abc import Mapping
from os import PathLike

import numpy as np

from neuron_sim import ops

KEYWORDS = ('meshes', 'max_parts', 'max_vertices')


def settings(value):
    """The keyword arguments of ``nonconvex_mesh.load`` given by ``Options(nonconvex=value)``.

    ``True`` decomposes every mesh geom with the default budgets; a mapping gives ``meshes`` (asset
    names), ``max_parts`` and ``max_vertices``.
    """
    from neuron_sim.errors import InvalidTypeError, OptionsError

    if value is True:
        return {}
    if isinstance(value, Mapping):
        unknown = sorted(set(value) - set(KEYWORDS))
        if unknown:
            raise OptionsError(f'contact Options.nonconvex: nonconvex takes {", ".join(KEYWORDS)}; unknown: '
                               f'{", ".join(unknown)}')
        return dict(value)
    raise InvalidTypeError('contact Options.nonconvex: nonconvex is True or a mapping of meshes, max_parts and '
                           'max_vertices')


def build_model(source, value):
    """The engine model of ``source`` with its mesh geoms decomposed (``nonconvex_mesh.load``).

    Without SciPy it raises :class:`~neuron_sim.errors.DependencyError` (also an ImportError) that names the
    ``mesh`` extra and the install command.
    """
    from neuron_sim.errors import InvalidTypeError

    if not isinstance(source, (str, PathLike)) and not callable(getattr(source, 'compile', None)):
        raise InvalidTypeError('contact Options.nonconvex: nonconvex decomposes the meshes of an MJCF path, MJCF text '
                               'or '
                               'mujoco.MjSpec source, not a compiled model')
    try:
        host = ops.locate('nonconvex_mesh', 'host')
    except ModuleNotFoundError as error:
        if (error.name or '').partition('.')[0] != 'scipy':
            raise
        from neuron_sim.errors import DependencyError

        raise DependencyError('contact Options(nonconvex=...) splits meshes with SciPy, which is not installed; '
                              'install the mesh extra: pip install ".[mesh]" (in the root of the source tree) '
                              'or pip install scipy') from error
    _, model = host.load(source, **settings(value))
    return model


def decomposed(model):
    """Whether ``model`` has decomposed meshes (its geom ids are piece ids, not MJCF ids)."""
    return 'geom_source' in model.arrays


def source_geoms(model, geom):
    """The MJCF geom ids of the model geom ids ``geom`` (any shape; negative ids and ids past the last model geom
    are kept).

    On a model with decomposed meshes each piece maps to its source geom (``geom_source``); on any other
    model the ids are returned unchanged. The ids must be model (piece) ids: the pieces of a split geom are
    added on its body, so a later MJCF geom can have another model id. The result has the dtype of ``geom``.
    """
    geom = np.asarray(geom)
    if not decomposed(model):
        return geom.copy()
    source = np.asarray(model.geom_source)
    inside = (geom >= 0) & (geom < len(source))
    return np.where(inside, source[np.clip(geom, 0, len(source) - 1)], geom).astype(geom.dtype)


def source_pieces(model, geoms):
    """The model geom ids of the MJCF geom ids ``geoms``: on a model with decomposed meshes every convex piece of
    each source geom, in id order; on any other model the ids as given (sorted, unique).

    Use it to widen a selection of MJCF geoms to the whole split geoms. A name looked up in the model's geom
    names gives a model id (the first piece of a split geom keeps the MJCF name); map it with
    :func:`source_geoms` first. On a model with decomposed meshes an id outside ``[0, model.nsourcegeom)``
    raises ``IndexError``.
    """
    geoms = np.unique(np.asarray(geoms, dtype=np.int64).reshape(-1))
    if not decomposed(model):
        return geoms.astype(np.intp)
    count = int(model.nsourcegeom)
    outside = geoms[(geoms < 0) | (geoms >= count)]
    if outside.size:
        raise IndexError(f'source_pieces: MJCF geom id {int(outside[0])} is outside [0, {count})')
    return np.flatnonzero(np.isin(np.asarray(model.geom_source), geoms)).astype(np.intp)


def piece_table(model, table, axis=0):
    """``table`` with one entry per model (piece) geom along ``axis``.

    On a model with decomposed meshes a table with one entry per MJCF geom (``model.nsourcegeom``) is expanded
    so that every piece takes the entry of its source geom; a table with one entry per piece, or any table of a
    model without decomposed meshes, is returned as given.
    """
    table = np.asarray(table)
    if not decomposed(model) or table.ndim == 0 or table.shape[axis] != int(model.nsourcegeom):
        return table
    return np.take(table, np.asarray(model.geom_source), axis=axis)


def source_bodies(model):
    """The body of each MJCF geom: ``source_body`` on a model with decomposed meshes, else ``geom_bodyid``.

    A decomposed model without ``source_body`` takes the body of the pieces of each source geom.
    """
    if not decomposed(model):
        return np.asarray(model.geom_bodyid)
    if 'source_body' in model.arrays:
        return np.asarray(model.source_body)
    source = np.asarray(model.geom_source)
    bodies = np.full(int(source.max()) + 1, -1, np.asarray(model.geom_bodyid).dtype)
    bodies[source] = model.geom_bodyid
    return bodies
