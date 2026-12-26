"""Binds the rendered segmentation and depth images of the step to instance_pixel_view: per-object pixel statistics."""

import numpy as np

from neuron_sim import ops


def run(raster_geomid, raster_depth, geom_bodyid, device, *, sim=None, instance_id=None, label_to_instance=None):
    """Measure the objects seen in ``raster_geomid`` and ``raster_depth`` ``(nenv, ncam, height, width)``.

    The images are those the render topic published in the last step. Pixel labels are geom IDs;
    ``label_to_instance`` maps each geom to its object and defaults to the body that carries the geom
    (``geom_bodyid``), so objects are bodies. ``instance_id`` lists the objects to measure, in output
    order, and defaults to every object of the table. Returns ``InstancePixelView`` with
    ``(nenv, ncam, len(instance_id))`` leading axes; nothing is written.

    The images hold model geom ids. On a Sim with contact ``Options(nonconvex=...)`` those are convex piece ids:
    a ``label_to_instance`` with one entry per MJCF geom is widened so that every piece takes the entry of the
    geom it was split from (``nonconvex_mesh.piece_table``); a table with one entry per piece is used as given.
    """
    if label_to_instance is not None and sim is not None:
        from neuron_sim.contact.wiring.nonconvex_mesh import piece_table

        label_to_instance = piece_table(sim._model, label_to_instance)
    table = _ids(geom_bodyid if label_to_instance is None else label_to_instance, 'label_to_instance')
    queries = np.unique(table[table >= 0]) if instance_id is None else _ids(instance_id, 'instance_id')
    return ops.run('instance_pixel_view', raster_geomid, raster_depth, table, queries, device=device)


def _ids(values, name):
    """Signed integer IDs from ``values``; an empty list is an empty selection, unsigned IDs are widened."""
    array = np.asarray(values)
    if array.size == 0:
        return array.astype(np.int64)
    if array.dtype.kind not in 'iu':
        raise TypeError(f'{name} holds integer IDs, got {array.dtype}')
    return array.astype(np.int64) if array.dtype.kind == 'u' else array
