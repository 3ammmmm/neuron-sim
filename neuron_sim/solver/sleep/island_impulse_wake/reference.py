"""Wake sleeping components from applied contact impulses, without integration."""

from typing import NamedTuple

import numpy as np

from neuron_sim.solver.sleep.island_sleep_update.reference import _components


class WakeResult(NamedTuple):
    delta_cvel: np.ndarray
    excited: np.ndarray
    wake: np.ndarray
    first: np.ndarray
    first_cvel: np.ndarray
    quiet_time: np.ndarray
    asleep: np.ndarray


def run(body_island, dynamic, quiet_time, asleep, inv_mass, inv_inertia, body_id, arm, frame,
        contact_id, valid, impulse, linear_threshold, angular_threshold, *, edges=None, edge_valid=None):
    """Reduce one frame of applied impulses in pgs_rigid_step conventions.

    Body fields (E,B) use current nonnegative island labels (-1 is isolated)
    and world inverse inertia (E,B,3,3). First valid occurrence of each ID
    per environment owns both the link and the impulse for this frame.
    Frame rows (E,C,3,3) rotate local point and pure torque triples (E,C,6)
    to world; endpoint 1 receives positive impulse, 0 negative. Arms are
    world offsets from each COM (E,C,2,3). Invalid slots are not read.

    Strict net speed limits (scalar or per environment) seed wake. Valid
    contacts, including zero-load links, and optional enabled edges (E,L,2)
    propagate it only between dynamic bodies. No clock advancement here.
    delta_cvel is diagnostic (angular then linear); first_cvel selects only
    sleeping-to-awake transitions, not an additional solver increment.
    Carry asleep and quiet_time forward, not impulses or connectivity.
    """
    nenv, nbody = body_island.shape
    dtype = quiet_time.dtype
    bodies = body_island.shape
    slots = valid.shape
    if valid.ndim != 2 or slots[0] != nenv or contact_id.shape != slots or body_id.shape != (*slots, 2):
        raise ValueError('inconsistent contact shapes')
    if any(field.shape != bodies for field in (dynamic, quiet_time, asleep, inv_mass)):
        raise ValueError('inconsistent body shapes')
    if (inv_inertia.shape != (*bodies, 3, 3) or arm.shape != (*slots, 2, 3)
            or frame.shape != (*slots, 3, 3) or impulse.shape != (*slots, 6)):
        raise ValueError('inconsistent inertia or contact geometry')
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (inv_mass, inv_inertia, arm, frame, impulse)
    ):
        raise ValueError('expected matching float32 or float64 fields')
    if any(mask.dtype != np.bool_ for mask in (dynamic, asleep, valid)):
        raise ValueError('expected boolean masks')
    if body_island.dtype.kind != 'i' or any(ids.dtype.kind not in 'iu' for ids in (body_id, contact_id)):
        raise ValueError('expected integer labels and IDs')
    linear, angular = (np.broadcast_to(np.asarray(limit, dtype=dtype), (nenv,))[:, None]
                       for limit in (linear_threshold, angular_threshold))
    if any(np.any(~np.isfinite(limit) | (limit < 0)) for limit in (linear, angular)):
        raise ValueError('expected finite nonnegative thresholds')

    live = np.zeros_like(valid)
    for env in range(nenv):
        active = np.flatnonzero(valid[env])
        _, first = np.unique(contact_id[env, active], return_index=True)
        live[env, active[first]] = True
    links, enabled = body_id, live
    if edges is not None or edge_valid is not None:
        if (edges is None or edge_valid is None or edge_valid.ndim != 2 or edge_valid.shape[0] != nenv
                or edges.shape != (*edge_valid.shape, 2) or edges.dtype.kind not in 'iu' or edge_valid.dtype != bool):
            raise ValueError('expected integer edge pairs and boolean validity')
        links = np.concatenate((body_id.astype(np.intp), edges.astype(np.intp)), axis=1)
        enabled = np.concatenate((live, edge_valid), axis=1)
    connected, bad = _components(body_island, dynamic, links, enabled)
    if bad.any():
        raise ValueError('enabled endpoint out of range')

    env, slot = np.nonzero(live)
    world = impulse[env, slot].reshape(-1, 2, 3) @ frame[env, slot]
    point, torque = world[:, 0], world[:, 1]
    wrench = np.zeros((*bodies, 6), dtype=dtype)
    for side, sign in enumerate((-1, 1)):
        body = body_id[env, slot, side]
        moving = dynamic[env, body]
        index = env[moving], body[moving]
        moment = np.cross(arm[env[moving], slot[moving], side], point[moving]) + torque[moving]
        np.add.at(wrench[..., :3], index, sign * moment)
        np.add.at(wrench[..., 3:], index, sign * point[moving])
    delta = np.zeros_like(wrench)
    delta[dynamic, :3] = np.einsum('nij,nj->ni', inv_inertia[dynamic], wrench[dynamic, :3])
    delta[dynamic, 3:] = inv_mass[dynamic, None] * wrench[dynamic, 3:]
    excited = ((np.hypot.reduce(delta[..., 3:], axis=-1) > linear)
               | (np.hypot.reduce(delta[..., :3], axis=-1) > angular))
    wake = (connected & excited[:, None, :]).any(axis=2)
    first = asleep & wake
    return WakeResult(delta, excited, wake, first, np.where(first[..., None], delta, 0),
                      np.where(wake, 0, quiet_time), asleep & ~wake)
