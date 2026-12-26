"""``spatial_load_regions`` before every step: loads from moving, oriented box regions added to ``xfrc_applied``."""

import numpy as np

from neuron_sim import ops
from neuron_sim.rigid.wiring.term_state import applied, per_env, step_count


def entry(*, step, xpos, xquat, xipos, xfrc_applied, load, device,
          start, stop, region_pos, region_quat, inner, outer, local_force, body_id, local_pos):
    """Replace the term's previous load in ``xfrc_applied`` with this step's region loads; return the total.

    ``step`` is the term's step counter ``spatial_load_regions_step`` (steps since attach or the last reset
    of the environment): it is the step index of this step, and the result holds it plus one. A region acts
    on steps ``[start, stop)``. Region tables (``start``, ``stop`` ``(R,)``, ``region_pos``, ``inner``,
    ``outer``, ``local_force`` ``(R, 3)``, ``region_quat`` ``(R, 4)``) and sample tables
    (``body_id`` ``(P,)`` of non-world bodies, ``local_pos`` ``(P, 3)``) are the same in every
    environment, or carry a leading ``nenv`` axis. ``load`` is the term's previous load; the result
    also holds the operator's ``active``, ``weight`` and ``point_force``.

    An environment whose body poses are not finite (it diverged) gets no region load on this step: its
    ``active`` is False and its ``weight``, ``point_force`` and load are zero. The other environments are
    computed as usual, so one diverged environment does not stop the step of the batch. The region and
    sample tables are still checked in full.
    """
    nenv, dtype = xfrc_applied.shape[0], xfrc_applied.dtype
    index, step = step_count(step)
    xpos, xquat, xipos = (np.asarray(field) for field in (xpos, xquat, xipos))
    good = (np.isfinite(xpos).all(axis=(1, 2)) & np.isfinite(xquat).all(axis=(1, 2))
            & np.isfinite(xipos).all(axis=(1, 2)))
    if not good.all():
        xpos, xipos = (np.where(good[:, None, None], field, 0).astype(field.dtype) for field in (xpos, xipos))
        identity = np.zeros_like(xquat)
        identity[..., 0] = 1
        xquat = np.where(good[:, None, None], xquat, identity).astype(xquat.dtype)
    result = ops.run(
        'spatial_load_regions', index, per_env(start, nenv, 1), per_env(stop, nenv, 1),
        per_env(region_pos, nenv, 2, dtype), per_env(region_quat, nenv, 2, dtype), per_env(inner, nenv, 2, dtype),
        per_env(outer, nenv, 2, dtype), per_env(local_force, nenv, 2, dtype), per_env(body_id, nenv, 1),
        per_env(local_pos, nenv, 2, dtype), xpos, xquat, xipos, device=device)
    active, weight, point_force, region_load = (
        np.asarray(field) for field in (result.active, result.weight, result.point_force, result.xfrc_applied))
    if not good.all():
        bad = ~good
        active, weight, point_force, region_load = (
            field.copy() for field in (active, weight, point_force, region_load))
        active[bad] = False
        weight[bad] = 0
        point_force[bad] = 0
        region_load[bad] = 0
    total, load = applied(xfrc_applied, load, region_load)
    return {'xfrc_applied': total, 'load': load, 'active': active, 'weight': weight,
            'point_force': point_force, 'step': step}
