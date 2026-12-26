"""Read a taxel grid from a simulation: the solved contacts on the device, the binning on the host."""

import numpy as np

from neuron_sim.contact.wiring.nonconvex_mesh import source_geoms
from neuron_sim.sensors.tactile.tactile_taxels.reference import taxel_readings
from neuron_sim.sensors.tactile.tactile_taxels.static import TaxelGrid


def tactile_taxels(sim, grid, *, env_ids=None, spread=0.0, capacity=None):
    """Return the taxel readings of ``grid`` for the current contacts of ``sim``.

    Parameters
    ----------
    sim : Sim
        The simulation the grid was made for.
    grid : TaxelGrid
        The layout from :func:`taxel_grid`.
    env_ids : sequence of int, optional
        Environments to read, in the order given; default all.
    spread : float, default 0.0
        Standard deviation in m of the Gaussian spread of each contact over the taxels; ``0`` bins each
        contact into one taxel.
    capacity : int, optional
        At most this many contacts of the pad per environment, deepest first (smallest contact distance, ties
        by contact slot); default every one. Contacts elsewhere in the scene do not count against it: the pad
        records are picked first and the limit applies to them.

    Returns
    -------
    TactileReading
        One row per selected environment.

    Raises
    ------
    InvalidTypeError
        ``grid`` is not a TaxelGrid, or ``capacity`` is not an integer (also a TypeError).
    InvalidArgumentError
        The grid names geoms or a site that this simulation does not have, or ``capacity`` is negative (also
        a ValueError).

    Notes
    -----
    The contacts come from the ``contact_report`` query on the simulation's device; the force of a record
    acts on its second geom, so a record whose first geom is the pad has its force negated, and a record
    between two geoms of the pad is skipped. The report names MJCF geoms; on a Sim with decomposed meshes the
    grid's piece ids are mapped to their mesh geom before the records are picked. Contacts and frames are
    those of the last solved frame (the last step or ``sim.forward()``). The query returns every contact
    slot; picking the pad records, the ``capacity`` limit (which also reads ``contact_dist``) and the binning
    run on the host.
    """
    from neuron_sim.errors import InvalidArgumentError, InvalidTypeError

    if not isinstance(grid, TaxelGrid):
        raise InvalidTypeError(f"tactile_taxels: grid must be a TaxelGrid, got {type(grid).__name__}")
    limit = _capacity(capacity)
    model = sim._model
    count = int(model.ngeom if grid.kind == "geom" else model.nsite)
    if not 0 <= grid.element < count or any(not 0 <= geom < int(model.ngeom) for geom in grid.geoms):
        raise InvalidArgumentError(f"tactile_taxels: grid {grid.name!r} does not belong to this simulation")
    pos_field, mat_field = f"{grid.kind}_xpos", f"{grid.kind}_xmat"
    frame = sim.read(pos_field, mat_field, env_ids=env_ids)
    rows = np.arange(sim.nenv) if env_ids is None else np.asarray(env_ids).astype(np.intp)
    report = sim.query("contact_report")        # every contact slot, so no pad contact is cut before the filter
    geom = report.geom[rows]
    slot = report.slot[rows]
    # contact_report names MJCF geoms: on a model with decomposed meshes the pieces of the pad map to their mesh.
    pads = np.unique(source_geoms(model, np.asarray(grid.geoms, dtype=np.int64)))
    sign = np.isin(geom[..., 1], pads).astype(np.int8) - np.isin(geom[..., 0], pads).astype(np.int8)
    valid = (sign != 0) & (slot >= 0)
    if limit is not None and limit < valid.shape[1]:
        valid &= _deepest(sim, env_ids, slot, valid, limit)
    force = sign[..., None] * report.force[rows]
    return taxel_readings(grid, frame[pos_field][:, grid.element], frame[mat_field][:, grid.element],
                          report.pos[rows], force, valid, spread=spread)


def _capacity(capacity):
    """``capacity`` as a nonnegative int, or ``None``; ``InvalidTypeError`` or ``InvalidArgumentError`` otherwise."""
    from operator import index

    from neuron_sim.errors import InvalidArgumentError, InvalidTypeError

    if capacity is None:
        return None
    if isinstance(capacity, (bool, np.bool_)):
        raise InvalidTypeError(f"tactile_taxels: capacity must be an integer, got {capacity!r}")
    try:
        limit = index(capacity)
    except TypeError:
        raise InvalidTypeError(f"tactile_taxels: capacity must be an integer, got {capacity!r}") from None
    if limit < 0:
        raise InvalidArgumentError(f"tactile_taxels: capacity must not be negative, got {limit}")
    return limit


def _deepest(sim, env_ids, slot, valid, limit):
    """``(n, k)`` bool: at most ``limit`` valid records per row, smallest contact distance first.

    The records come in contact-slot order, so a stable sort breaks ties by slot, as ``contact_report`` does
    for a reduced capacity.
    """
    dist = np.asarray(sim.read("contact_dist", env_ids=env_ids)["contact_dist"], dtype=np.float64)
    depth = np.where(valid, np.take_along_axis(dist, np.maximum(slot, 0).astype(np.intp), axis=1), np.inf)
    order = np.argsort(depth, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(order.shape[1]), order.shape), axis=1)
    return rank < limit
