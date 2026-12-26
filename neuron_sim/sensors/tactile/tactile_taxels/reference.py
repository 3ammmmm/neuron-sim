"""Bin contact forces into the taxels of a grid: the NumPy reference of the tactile sensor."""

import numpy as np

from neuron_sim.sensors.tactile.tactile_taxels.static import TactileReading


def _array(name, value, shape, dtype=None):
    from neuron_sim.errors import ShapeError

    value = np.asarray(value, dtype=dtype)
    if value.ndim != len(shape) or any(want is not None and got != want
                                       for got, want in zip(value.shape, shape, strict=True)):
        text = ", ".join("?" if want is None else str(want) for want in shape)
        raise ShapeError(f"taxel_readings: {name} must have shape ({text}), got {value.shape}")
    return value


def taxel_readings(grid, frame_pos, frame_mat, contact_pos, contact_force, valid, *, spread=0.0):
    """Normal and tangential force per taxel from contact points and the forces they put on the pad.

    Parameters
    ----------
    grid : TaxelGrid
        The layout from :func:`taxel_grid`.
    frame_pos : array_like
        ``(n, 3)`` world position of the grid's geom or site in each environment.
    frame_mat : array_like
        ``(n, 3, 3)`` world rotation of that geom or site (columns are its axes in the world).
    contact_pos : array_like
        ``(n, k, 3)`` world contact points.
    contact_force : array_like
        ``(n, k, 3)`` world force each contact puts on the pad.
    valid : array_like
        ``(n, k)`` bool: the record is a contact of the pad.
    spread : float, default 0.0
        Standard deviation in m of a Gaussian that spreads each contact over the taxel centres. ``0``
        puts each contact on the one taxel that contains it. The weights of a contact are normalised to
        sum to one, so the force summed over the taxels equals the force of the counted contacts either way.

    Returns
    -------
    TactileReading
        ``normal``, ``shear`` and ``pressure`` per taxel, ``total`` world force and ``count`` per row.

    Notes
    -----
    In the pad frame a contact point has the coordinates ``a`` (along ``u``), ``b`` (along ``v``) and ``c``
    (along the outward normal ``n``, zero on the face). A contact is counted when it is valid, lies on the
    face rectangle (``|a| <= half[0]``, ``|b| <= half[1]``), is within ``depth`` of the face plane
    (``|c| <= depth``) and presses into the pad (its force along ``-n`` is positive). Contacts that pull
    (adhesion) are not counted. A point on a taxel border goes to the taxel with the larger index; points
    on the far edge go to the last row or column. Shear is the force along ``u`` and ``v``.
    """
    from neuron_sim.errors import InvalidArgumentError

    frame_mat = np.asarray(frame_mat)
    n = frame_mat.shape[0] if frame_mat.ndim else 0
    contact_pos = np.asarray(contact_pos)
    k = contact_pos.shape[1] if contact_pos.ndim > 1 else 0
    dtype = np.result_type(np.asarray(contact_force).dtype, frame_mat.dtype, np.float32)
    frame_pos = _array("frame_pos", frame_pos, (n, 3), dtype)
    frame_mat = _array("frame_mat", frame_mat, (n, 3, 3), dtype)
    contact_pos = _array("contact_pos", contact_pos, (n, k, 3), dtype)
    contact_force = _array("contact_force", contact_force, (n, k, 3), dtype)
    valid = _array("valid", valid, (n, k), bool)
    spread = float(spread)
    if not np.isfinite(spread) or spread < 0:
        raise InvalidArgumentError(f"taxel_readings: spread must be finite and nonnegative, got {spread}")

    rows, cols = grid.shape
    half_u, half_v = grid.half
    axes = np.asarray(grid.axes, dtype)
    center = np.asarray(grid.center, dtype)
    # Rotate world vectors into the frame (R^T x), then into the pad axes u, v, n.
    point = np.einsum("nji,nkj->nki", frame_mat, contact_pos - frame_pos[:, None, :]) - center
    force = np.einsum("nji,nkj->nki", frame_mat, contact_force)
    a, b, c = np.moveaxis(point @ axes.T, -1, 0)
    fu, fv, fn = np.moveaxis(force @ axes.T, -1, 0)
    fn = -fn
    counted = (valid & (np.abs(a) <= half_u) & (np.abs(b) <= half_v) & (np.abs(c) <= grid.depth)
               & (fn > 0))
    # Records that are not counted take no part below, whatever they hold.
    a, b, fu, fv, fn = (np.where(counted, value, 0) for value in (a, b, fu, fv, fn))

    du, dv = 2.0 * half_u / cols, 2.0 * half_v / rows
    if spread == 0.0:
        col = np.clip(np.floor((a + half_u) / du), 0, cols - 1).astype(np.intp)
        row = np.clip(np.floor((b + half_v) / dv), 0, rows - 1).astype(np.intp)
        env, slot = np.nonzero(counted)
        flat = row[env, slot] * cols + col[env, slot]
        normal = np.zeros((n, rows * cols), dtype)
        shear = np.zeros((n, rows * cols, 2), dtype)
        np.add.at(normal, (env, flat), fn[env, slot])
        np.add.at(shear, (env, flat), np.stack((fu[env, slot], fv[env, slot]), axis=-1))
        normal = normal.reshape(n, rows, cols)
        shear = shear.reshape(n, rows, cols, 2)
    else:
        centre_u = -half_u + (np.arange(cols, dtype=dtype) + 0.5) * du
        centre_v = -half_v + (np.arange(rows, dtype=dtype) + 0.5) * dv
        distance = ((b[..., None, None] - centre_v[:, None]) ** 2 + (a[..., None, None] - centre_u) ** 2)
        # Shift by the nearest centre so that the largest weight is one and the sum never underflows.
        distance -= distance.min(axis=(-2, -1), keepdims=True)
        weight = np.exp(-distance / (2.0 * spread * spread))
        weight /= weight.sum(axis=(-2, -1), keepdims=True)
        normal = np.einsum("nk,nkrc->nrc", fn, weight)
        shear = np.einsum("nkd,nkrc->nrcd", np.stack((fu, fv), axis=-1), weight)

    total = np.where(counted[..., None], contact_force, 0).sum(axis=1)
    return TactileReading(normal=normal.astype(dtype, copy=False), shear=shear.astype(dtype, copy=False),
                          pressure=(normal / dtype.type(grid.area)).astype(dtype, copy=False),
                          total=total.astype(dtype, copy=False),
                          count=counted.sum(axis=1).astype(np.int32))
