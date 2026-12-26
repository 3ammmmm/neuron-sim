"""Layered drums at cable ends (``cable_drum_angle``, ``cable_drum_speed``): one drum step before the cable step,
loaded by the tension of the end segment of the committed chain; the cable the drum pays out (or winds on) in
that step drives the ``speed`` control of the end segment."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _supports


def run(sim, device, angle, angular_velocity, ends, drive_torque, core_radius, width, diameter, layers, inertia):
    """``ends`` (bool) marks the cable ends wound on a drum; ``drive_torque``, ``core_radius``, ``width``,
    ``diameter``, ``layers`` and ``inertia`` broadcast to (cable, end), ends in material order. The cable pulls
    each drum with the positive part of the committed tension of its end segment (none when the cable has no
    live segment); ``dt`` is the model timestep. ``angle`` and ``angular_velocity`` (env, cable, end) are the
    drum states of the previous step. The cable gained by payout over the step, divided by ``dt``, replaces
    the ``speed`` control of the end segment in the bound frame (the two drums of a one-segment cable add),
    so the reel of the coming advance moves that segment's length with the drum. Returns the new drum states
    (written as state) with the layer, entry radius, wound length, the cable gained by payout and the load
    torque per end (env, cable, end)."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    dtype = snapshot['position'].dtype
    ncable = snapshot['position'].shape[1]
    active = _supports.per_end(ends, ncable, (), bool)
    drive, core, width, diameter, layers, inertia = (
        _supports.per_end(value, ncable, (), dtype)
        for value in (drive_torque, core_radius, width, diameter, layers, inertia))
    pull = np.zeros(np.shape(angle), dtype)
    lower = np.full(np.shape(angle), -1, np.intp)
    for group in solver.chains(snapshot):
        if not len(group.edges):
            continue
        _, segment = _supports.neighbours(_supports.ends(group, snapshot))
        pull[group.env, group.cable] = np.maximum(_supports.pick(group.segments(snapshot['tension']), segment), 0)
        lower[group.env, group.cable] = _supports.pick(group.slots, segment)
    out = {'angle': np.array(angle, copy=True), 'angular_velocity': np.array(angular_velocity, copy=True)}
    for name in ('radius', 'wound_length', 'actual_change', 'load_torque'):
        out[name] = np.zeros(np.shape(angle), dtype)
    out['layer'] = np.zeros(np.shape(angle), np.int64)
    env, cable, side = np.nonzero(np.broadcast_to(active, np.shape(angle)))
    if env.size:
        dt = _supports.timestep(sim)
        result = ops.run('cable_layered_spool', np.asarray(angle)[env, cable, side][None].astype(dtype),
                         np.asarray(angular_velocity)[env, cable, side][None].astype(dtype),
                         drive[cable, side][None], pull[env, cable, side][None], core[cable, side][None],
                         width[cable, side][None], diameter[cable, side][None], layers[cable, side][None],
                         inertia[cable, side][None], dt, device=device)
        for name in ('angle', 'angular_velocity', 'layer', 'radius', 'wound_length', 'actual_change', 'load_torque'):
            out[name][env, cable, side] = getattr(result, name)[0]
        slot = lower[env, cable, side]
        wound = slot >= 0
        where = env[wound], cable[wound], slot[wound]
        rate = np.zeros(snapshot['position'].shape[:-1], dtype)
        driven = np.zeros(rate.shape, bool)
        np.add.at(rate, where, out['actual_change'][env, cable, side][wound] / dt)
        driven[where] = True
        solver.load(snapshot['node_id'], speed=np.where(driven, rate, np.nan))
    return out
