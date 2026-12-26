"""Heat exchange between bound PBD points and rigid bodies after each step of the pbd-rigid link.

The link names nodes and bodies by identity; the glue turns them into node slots and model body indices, so
``temperature_body`` is (env, nbody) like the other links and bodies outside the link stay unchanged.

An environment in which an active link (a valid link whose nodes and body are valid) has a non-finite weight, a
node it weighs above zero a non-finite PBD temperature, or its body a non-finite temperature, does not exchange:
the operator sees a finite stand-in for the row, and the PBD and body temperatures of the row stay as they are.
The other environments exchange as usual; when every environment is such a row the term does not run. Other
invalid inputs (weights that are negative or do not sum to one, a capacity or resistance that is not positive)
are refused for the whole batch, as before.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def diverged(temperature, body_temperature, weights, active, bindings, body_id):
    """(env,) bool: the rows in which an ``active`` (env, link) link has a non-finite weight in ``weights``
    (env, link, width), a node of ``bindings`` (link, width) with a positive weight a non-finite ``temperature``
    (env, node), or its body ``body_id`` (link,) a non-finite ``body_temperature`` (env, body)."""
    weights = np.asarray(weights)
    used = active[..., None] & (weights > 0)
    return ((active[..., None] & ~np.isfinite(weights)).any(axis=(1, 2))
            | (used & ~np.isfinite(temperature[:, bindings])).any(axis=(1, 2))
            | (active & ~np.isfinite(body_temperature[:, body_id])).any(axis=1))


def entry(temperature, valid, fixed, body_temperature, link_nodes, link_bodies, weights, constraint_valid,
          body_valid, sim, device, *, capacity, body_capacity, body_fixed, resistance):
    from neuron_sim.coupling.pbd_rigid import pbd_rigid_ports, pbd_rigid_step

    config = pbd_rigid_step._config(sim._model)
    dtype = temperature.dtype
    bindings = pbd_rigid_ports._slots(np.asarray(config.topology.node_id, np.uint64), link_nodes[0])
    slots = pbd_rigid_ports._slots(np.asarray(config.rigid_id, np.uint64), link_bodies[0])
    bodies = np.asarray(config.bodies, np.intp)
    body_id = bodies[slots]
    valid_body = np.zeros(body_temperature.shape, bool)
    valid_body[:, bodies] = body_valid
    links = constraint_valid.shape
    weights = weights.astype(dtype, copy=False)
    active = constraint_valid & valid[:, bindings].all(axis=-1) & valid_body[:, body_id]
    bad = diverged(temperature, body_temperature, weights, active, bindings, body_id)
    if bad.all():
        return {'temperature_pbd': temperature, 'temperature_body': body_temperature}
    # every per-environment input of a bad row is the first good row's, so the operator sees a whole valid row
    rows = _joined.stand_in(dict(
        temperature=temperature, capacity=np.broadcast_to(np.asarray(capacity, dtype), temperature.shape),
        fixed=fixed, valid=valid, body_temperature=body_temperature,
        body_capacity=np.broadcast_to(np.asarray(body_capacity, dtype), body_temperature.shape),
        body_fixed=np.broadcast_to(np.asarray(body_fixed, bool), body_temperature.shape), body_valid=valid_body,
        weights=weights, resistance=np.broadcast_to(np.asarray(resistance, dtype), links),
        constraint_valid=constraint_valid), bad)
    result = ops.run(
        'pbd_rigid_heat', dtype.type(sim._model.opt.timestep), rows['temperature'], rows['capacity'],
        rows['fixed'], rows['valid'], rows['body_temperature'], rows['body_capacity'], rows['body_fixed'],
        rows['body_valid'], bindings, rows['weights'], body_id, rows['resistance'], rows['constraint_valid'],
        device=device)
    return {'temperature_pbd': _joined.keep(np.asarray(result.temperature), temperature, bad),
            'temperature_body': _joined.keep(np.asarray(result.body_temperature), body_temperature, bad)}
