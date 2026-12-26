"""World-space contact motion and signed work over continuous contact intervals."""

from typing import NamedTuple

import numpy as np


class PairWork(NamedTuple):
    generation: np.ndarray
    key: np.ndarray
    count: np.ndarray
    power: np.ndarray
    work: np.ndarray


class ContactSlipView(NamedTuple):
    active: np.ndarray
    velocity: np.ndarray
    approach: np.ndarray
    slip: np.ndarray
    spin: np.ndarray
    power: np.ndarray
    pairs: PairWork


def _accumulate(keys, power, dt, generation, reset, previous):
    if previous is not None:
        if (previous.generation.shape != generation.shape or previous.work.dtype != power.dtype
                or np.any(generation < previous.generation)):
            raise ValueError("incompatible history or stale generation")
        env = previous.key[:, 0]
        keep = (previous.count > 0) & ~reset[env] & (generation[env] == previous.generation[env])
        keys = np.concatenate((keys, previous.key[keep]))

    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    current = inverse[:power.size]
    count = np.bincount(current, minlength=len(unique))
    total = np.zeros(len(unique), dtype=power.dtype)
    np.add.at(total, current, power)
    work = total * dt
    if previous is not None:
        work[inverse[power.size:]] += previous.work[keep]
    return PairWork(generation.copy(), unique, count, total, work)


def stalled_rows(model, data, local_force, geom_bodyid=None):
    """Environments with an active slot whose inputs are not finite, ``(nenv,)`` bool.

    The inputs of a slot are the ``cvel`` and the ``subtree_com`` of the tree root of both of its
    bodies, its ``contact_pos``, ``contact_frame`` and ``local_force``. Such an environment diverged.
    Slots whose geometry ids are out of range are skipped here; the operator refuses them.
    """
    bodies = np.asarray(model.geom_bodyid if geom_bodyid is None else geom_bodyid)
    active = np.asarray(data.contact_cand) >= 0
    env, slot = np.nonzero(active)
    geom = np.asarray(data.contact_geom)[env, slot]
    valid = ((geom >= 0) & (geom < len(bodies))).all(axis=1)
    env, slot, geom = env[valid], slot[valid], geom[valid]
    body = bodies[geom]
    finite = (np.isfinite(data.cvel[env[:, None], body]).all(axis=(1, 2))
              & np.isfinite(data.subtree_com[env[:, None], model.body_rootid[body]]).all(axis=(1, 2))
              & np.isfinite(data.contact_pos[env, slot]).all(axis=1)
              & np.isfinite(data.contact_frame[env, slot]).all(axis=(1, 2))
              & np.isfinite(local_force[env, slot]).all(axis=1))
    stalled = np.zeros(data.nenv, bool)
    stalled[env[~finite]] = True
    return stalled


def hold_rows(view, stalled, previous=None, reset=None):
    """``view`` with the environments ``stalled`` held: no active slot, zero slot values, history carried.

    The open pair records (count above zero) of ``previous`` for a held environment are carried
    unchanged, with its previous generation, so they continue once the environment is finite again;
    a held environment that is also ``reset`` carries nothing. Works on the views of every device.
    """
    stalled = np.asarray(stalled, bool)
    if not stalled.any():
        return view
    slots = []
    for values in view[:-1]:
        values = np.array(values, copy=True)
        values[stalled] = 0
        slots.append(values)
    pairs = view.pairs
    reset = np.zeros(stalled.shape, bool) if reset is None else np.asarray(reset, bool)
    out_generation = np.array(pairs.generation, copy=True)
    keep = ~stalled[pairs.key[:, 0]] if len(pairs.key) else np.zeros(0, bool)
    parts = [(pairs.key[keep], pairs.count[keep], pairs.power[keep], pairs.work[keep])]
    if previous is not None:
        held = stalled & ~reset
        out_generation[held] = np.asarray(previous.generation)[held]
        if len(previous.key):
            carry = held[previous.key[:, 0]] & (previous.count > 0)
            parts.append((previous.key[carry], previous.count[carry], previous.power[carry], previous.work[carry]))
    key, count, power, work = (np.concatenate([np.asarray(part[index], dtype=like.dtype) for part in parts])
                               .reshape(-1, *like.shape[1:])
                               for index, like in enumerate((pairs.key, pairs.count, pairs.power, pairs.work)))
    order = np.lexsort(key.T[::-1]) if len(key) else np.zeros(0, np.intp)
    held_pairs = pairs._replace(generation=out_generation, key=key[order], count=count[order],
                                power=power[order], work=work[order])
    return view._replace(**dict(zip(view._fields[:-1], slots, strict=True)), pairs=held_pairs)


def contact_slip_view(model, data, local_force, dt, generation, *, previous=None, reset=None, geom_bodyid=None):
    """Read fixed contact slots and decoded local (force, torque) on geom 2.

    Velocity has shape (env, slot, side, xyz). Slip is side 2 minus side 1
    projected onto the tangent plane, approach is positive when closing, and
    spin is relative angular velocity along the normal. Power is signed F_t·v_t
    (negative for friction), excluding normal and rotational work.

    Pass the last result's pairs as previous, keeping environment order fixed.
    Keys are sorted (env, lower geom, higher geom). Count zero reports final
    work once. A new generation or True reset row discards history before
    integrating this frame, without emitting an end record for the old row.

    geom_bodyid is the body of each geometry ID that contact_geom holds and
    defaults to model.geom_bodyid. A caller that reports other IDs than the
    model's (the source geoms of decomposed meshes) passes their body table;
    the keys then name those IDs.

    An environment with an active slot whose inputs are not finite (it diverged) is held
    (:func:`hold_rows`): its slots report inactive and zero, and its open pair records are carried
    unchanged. The other environments are computed as usual.
    """
    batch = (data.nenv,)
    dtype = np.dtype(data.dtype)
    slots = data.contact_cand.shape
    if len(slots) != 2 or slots[:1] != batch or data.contact_cand.dtype.kind != 'i':
        raise ValueError("expected signed contact candidate IDs per slot")
    if data.contact_geom.shape != (*slots, 2) or data.contact_geom.dtype.kind not in 'iu':
        raise ValueError("expected two geometry IDs per slot")
    if dtype not in (np.float32, np.float64):
        raise ValueError("expected float32 or float64")
    for values, shape in ((data.contact_pos, (*slots, 3)), (data.contact_frame, (*slots, 3, 3)),
                          (local_force, (*slots, 6)), (data.cvel, (*batch, model.nbody, 6)),
                          (data.subtree_com, (*batch, model.nbody, 3))):
        if values.shape != shape or values.dtype != dtype:
            raise ValueError("inconsistent contact or body shape or precision")
    dt = np.asarray(dt)
    if dt.ndim or dt.dtype.kind not in 'iuf' or not 0 < dt <= np.finfo(dtype).max:
        raise ValueError("expected a positive finite timestep")
    dt = dtype.type(dt)
    if dt == 0:
        raise ValueError("timestep underflow")
    generation = np.asarray(generation)
    if generation.shape != batch or generation.dtype.kind not in 'iu' or np.any(generation < 0):
        raise ValueError("expected nonnegative integer generations per environment")
    bodies = np.asarray(model.geom_bodyid if geom_bodyid is None else geom_bodyid)
    if (bodies.ndim != 1 or bodies.dtype.kind not in 'iu' or np.any(bodies < 0)
            or np.any(bodies >= model.nbody)):
        raise ValueError("expected a body per geometry ID")
    reset = np.zeros(batch, bool) if reset is None else np.asarray(reset)
    if reset.shape != batch or reset.dtype != np.bool_:
        raise ValueError("expected boolean reset mask per environment")

    active = data.contact_cand >= 0
    env, slot = np.nonzero(active)
    geom = data.contact_geom[env, slot]
    if np.any(geom < 0) or np.any(geom >= len(bodies)) or np.any(geom[:, 0] == geom[:, 1]):
        raise ValueError("invalid active geometry pair")
    stalled = stalled_rows(model, data, local_force, bodies)
    if stalled.any():
        active = active & ~stalled[:, None]
        env, slot = np.nonzero(active)
        geom = data.contact_geom[env, slot]
    body = bodies[geom]
    cvel = data.cvel[env[:, None], body]
    origin = data.subtree_com[env[:, None], model.body_rootid[body]]
    pos = data.contact_pos[env, slot]
    frame = data.contact_frame[env, slot]
    load = local_force[env, slot]
    gram = frame @ frame.swapaxes(1, 2)
    if np.any(np.abs(gram - np.eye(3, dtype=dtype)) > 16 * np.finfo(dtype).eps):
        raise ValueError("expected orthonormal contact frame")

    omega = cvel[..., :3]
    velocity = cvel[..., 3:] + np.cross(omega, pos[:, None] - origin)
    relative = velocity[:, 1] - velocity[:, 0]
    local = np.einsum('nij,nj->ni', frame, relative)
    slip = np.einsum('ni,nij->nj', local[:, 1:], frame[:, 1:])
    spin = np.sum((omega[:, 1] - omega[:, 0]) * frame[:, 0], axis=1)
    power = np.sum(load[:, 1:3] * local[:, 1:], axis=1)
    keys = np.column_stack((env, np.sort(geom, axis=1).astype(np.intp)))
    pairs = _accumulate(keys, power, dt, generation, reset, previous)

    def scatter(values):
        result = np.zeros((*slots, *values.shape[1:]), dtype=dtype)
        result[env, slot] = values
        return result

    view = ContactSlipView(active, scatter(velocity), scatter(-local[:, 0]), scatter(slip),
                           scatter(spin), scatter(power), pairs)
    return hold_rows(view, stalled, previous, reset)
