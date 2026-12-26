"""Heat exchange between cable ends and rigid bodies after each step of the cable-rigid link.

The cable keeps its own temperature: the link field ``temperature`` (env, ncable, nsegment), one value per
segment, the value its thermal expansion reads. A joint names a flat cable node slot (cable * capacity + node)
that is a live end of its cable, and a model body. The end node takes the temperature of the one segment it
bounds, and node_capacity is the heat capacity of that end (J/K). The node temperatures the operator returns go
back to those segments, in the current grid and in the previous grid of the link (the step restores the
previous grid into the current one); every other segment is unchanged. Two different ends that bound the same
segment (a cable of one segment joined at both ends) are refused.

An environment whose cable holds a non-finite temperature on a live segment, or whose bodies hold a non-finite
``temperature_body``, does not exchange (:func:`diverged`, :func:`entry`): the operator sees a finite stand-in for
the row, and its cable and body temperatures stay as they are. The other environments exchange as usual.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def segments(node_id, joints):
    """Cable slot, segment slot and flat node slot of every joint, each (env, joint)."""
    nenv, ncable, capacity = node_id.shape
    joints = np.asarray(joints)
    if joints.ndim not in (2, 3) or joints.shape[-1] != 2 or joints.dtype.kind not in 'iu':
        raise ValueError('cable_rigid_heat: joints are (slot, 2) or (env, slot, 2) integer (node, body) pairs')
    node = np.broadcast_to(joints[..., 0], (nenv, joints.shape[-2])).astype(np.intp)
    if np.any(node < 0) or np.any(node >= ncable * capacity):
        raise ValueError(f'cable_rigid_heat: joint node slots must be below ncable * capacity ({ncable * capacity})')
    cable, slot = np.divmod(node, capacity)
    segment = np.empty_like(node)
    for env, joint in np.ndindex(node.shape):
        live = np.flatnonzero(node_id[env, cable[env, joint]] >= 0)
        if live.size < 2 or slot[env, joint] not in (live[0], live[-1]):
            raise ValueError(f'cable_rigid_heat: joint {joint} of environment {env} does not name a live cable end')
        segment[env, joint] = live[0] if slot[env, joint] == live[0] else live[-2]
        owner = (cable[env] == cable[env, joint]) & (segment[env] == segment[env, joint])
        if np.any(node[env, :joint + 1][owner[:joint + 1]] != node[env, joint]):
            raise ValueError(f'cable_rigid_heat: two ends of environment {env} bound one segment')
    return cable, segment, node


def diverged(temperature, node_id, body_temperature=None):
    """(env,) bool: the environments whose cable holds a NaN or an Inf temperature on a live segment (a segment
    is on the lower of two successive live slots, as ``cable_step_state.nonfinite_rows`` places it), or, when
    ``body_temperature`` (env, nbody) is given, whose bodies hold one (any body: the operator refuses a non-finite
    body temperature in any slot, as the cloth-rigid term counts every body)."""
    nodes = np.asarray(node_id) >= 0
    later = np.flip(np.logical_or.accumulate(np.flip(nodes, -1), axis=-1), -1)
    edges = nodes[..., :-1] & later[..., 1:]
    bad = (edges & ~np.isfinite(temperature)).any(axis=(1, 2))
    if body_temperature is not None:
        body = np.asarray(body_temperature)
        bad = bad | ~np.isfinite(body).reshape(len(body), -1).all(axis=1)
    return bad


def entry(temperature, node_id, body_temperature, opt, device, *, joints, old=None, **constants):
    """One exchange after the step. An environment whose cable temperatures or body temperatures diverged
    (:func:`diverged`) does not stop the others: the operator sees zero node temperatures and the first finite
    row's body temperatures for it, it exchanges no heat, its body temperatures stay (NaN included), its current
    segment temperatures stay as they are, and its previous grid keeps ``old`` (the link's ``old_temperature``)
    when given, else the current values. When every environment diverged the operator does not run."""
    cable, segment, node = segments(node_id, joints)
    nenv, ncable, capacity = node_id.shape
    rows = np.arange(nenv)[:, None]
    bad = diverged(temperature, node_id, body_temperature)
    if bad.all():
        kept = temperature.copy()
        return {'grid_temperature': kept, 'old_temperature': kept.copy() if old is None else np.array(old, copy=True),
                'temperature_body': np.array(body_temperature, copy=True)}
    node_temperature = np.zeros((nenv, ncable * capacity), temperature.dtype)
    node_temperature[rows, node] = temperature[rows, cable, segment]
    feed = body_temperature
    if bad.any():
        # the operator refuses a non-finite temperature for the whole batch: a diverged row is fed zero node
        # temperatures and a finite row's body temperatures, and its results are not used
        node_temperature[bad] = 0
        feed = _joined.stand_in(np.asarray(body_temperature), bad)
    dt = temperature.dtype.type(opt.timestep)
    result = ops.run('cable_rigid_heat', node_temperature, feed, joints=joints, dt=dt, device=device,
                     **constants)
    updated = temperature.copy()
    updated[rows, cable, segment] = result.node_temperature[rows, node]
    body = result.body_temperature
    previous = updated.copy()
    if bad.any():
        updated[bad] = temperature[bad]
        previous[bad] = (temperature if old is None else np.asarray(old, temperature.dtype))[bad]
        body = np.array(body, copy=True)
        body[bad] = np.asarray(body_temperature, body.dtype)[bad]
    return {'grid_temperature': updated, 'old_temperature': previous, 'temperature_body': body}
