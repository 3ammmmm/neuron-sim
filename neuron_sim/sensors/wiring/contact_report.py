"""Binds the simulation's solved frame to contact_report: ``sim.query("contact_report", ...)``.

The operator's own host entry reads the frame the simulation holds (``sim._data``) as it is: the
NumPy reference on the cpu device (``'reference'``), the kernel in the simulator on ``'sim'``, and on ``'trn'`` the
device-resident frame, which stays on the device. The contacts and solver rows are those of the
last solved frame (the last step or ``sim.forward()``); nothing is stepped or written.

Geometry ids are MJCF geom ids, as ``sim.read("contact_geom")`` gives them. On a Sim built with contact
``Options(nonconvex=...)`` the step stores the ids of the convex pieces; this query maps each record to
the mesh geom it came from, takes ``geom_ids`` as MJCF ids and sums ``net_force`` over every piece of a
mesh geom. On any other model the ids are the model ids and the report is the operator's as it is.
"""

from dataclasses import replace
from operator import index

import numpy as np

from neuron_sim import ops
from neuron_sim.contact.wiring.nonconvex_mesh import decomposed, source_bodies, source_geoms

NAME = 'contact_report'


def geom_count(sim):
    """The number of geometries the query names: MJCF geoms on a model with decomposed meshes, else ``ngeom``."""
    return len(source_bodies(sim._model))


def run(sim, device, *, geom_ids=None, capacity=None):
    """Report the current contacts with world forces, and the signed net force on each of ``geom_ids``.

    ``geom_ids`` (distinct MJCF geometry ids, default all) and ``capacity`` (at most this many records,
    deepest first; default every contact slot) are those of the operator. Returns ``ContactReport``.
    """
    entry = ops.locate(NAME, 'host').contact_report
    model = sim._model
    if not decomposed(model):
        return entry(model, sim._data, geom_ids=geom_ids, capacity=capacity, device=device)
    count = geom_count(sim)
    ids = tuple(range(count)) if geom_ids is None else tuple(map(index, geom_ids))
    if any(not 0 <= geom < count for geom in ids) or len(set(ids)) != len(ids):
        raise ValueError('expected distinct model geometry ids')
    # The operator sums per piece id; take its records alone and sum on the MJCF ids here.
    report = entry(model, sim._data, geom_ids=(), capacity=capacity, device=device)
    geom = source_geoms(model, report.geom)
    force = report.force
    net_force = np.zeros((force.shape[0], len(ids), 3), force.dtype)
    for column, target in enumerate(ids):
        side = (geom[..., 1] == target).astype(force.dtype) - (geom[..., 0] == target)
        net_force[:, column] = (side[..., None] * force).sum(axis=1)
    return replace(report, geom=geom, net_force=net_force)
