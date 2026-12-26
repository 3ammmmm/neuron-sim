"""Sweep one convex model geom through the current scene of a simulation, without touching its contact slots."""

from types import SimpleNamespace

from neuron_sim import ops


def run(sim, device, geom_xpos, geom_xmat, shape, start, rotation, displacement=0., candidates=None):
    """Return the ``Batch`` of ``shape_query`` for the current geom poses.

    ``shape`` is the model geom used as the moving template; ``start`` (3,) or (nenv, 3),
    ``rotation`` (3, 3) or (nenv, 3, 3) and ``displacement`` (3,) or (nenv, 3) give its world pose and
    sweep; ``candidates`` optionally limits the target geoms. Targets are spheres, capsules, boxes, convex
    meshes and planes; with ``candidates=None`` other geoms are skipped, and naming one in ``candidates``
    raises ``ValueError``. The query runs in the simulation's
    precision on the simulation's device; the result fields are ``hit``, ``fraction``, ``geom``,
    ``point``, ``normal``, ``overlaps`` and ``count``. On a model built with ``Options(nonconvex=...)`` the
    geom ids (``shape``, ``candidates``, ``geom``) are the MJCF geom ids, ``overlaps`` has one column per
    MJCF geom, and a decomposed mesh cannot be the moving shape (``ValueError``).
    """
    model = sim._model.cast(sim._data.dtype)
    poses = SimpleNamespace(geom_xpos=geom_xpos, geom_xmat=geom_xmat)
    return ops.locate('shape_query', 'host').shape_query(model, poses, shape, start, rotation, displacement,
                                                          candidates=candidates, device=device)
