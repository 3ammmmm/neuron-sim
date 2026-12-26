"""A train of masses sliding along the committed cable chains, kept in order with a minimum spacing: one step
of every slider train on the frozen chain before the cable step (``cable_slider_arc``,
``cable_slider_speed``); the momentum the train exchanges with the cable joins the nodal loads of the coming
step."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _sliders


def run(sim, device, arc, speed, mass, cable, min_spacing, iterations, external_force):
    """``arc`` (env, slider) is the distance from the first live node of the slider's cable, ``speed`` its
    speed relative to the cable; the sliders of one cable form a train ordered by arc (ties by slider row).
    ``min_spacing`` (m), the projection sweeps ``iterations`` and ``external_force`` (3,) or (slider, 3) are
    shared by all environments; ``dt`` is the model timestep. Returns the new arc, speed and world velocity per
    slider (written as state), the pair impulse per slider and the nodal load (node impulse over ``dt``)
    added to the coming step."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    dt = _sliders.timestep(sim)
    position = snapshot['position']
    new_arc, new_speed = _sliders.copies(arc, speed)
    velocity = np.zeros((*np.shape(arc), 3), position.dtype)
    pair = np.zeros(np.shape(arc), position.dtype)
    force = np.zeros_like(position)
    applied = _sliders.per_slider(external_force, np.shape(arc)[1], (3,), position.dtype)
    for rows in _sliders.riders(solver, snapshot, cable):
        result = ops.run('cable_slider_train', rows.nodes(position), rows.nodes(snapshot['velocity']),
                         rows.members.astype(np.int32), rows.sliders(arc), rows.sliders(speed), rows.sliders(mass),
                         min_spacing, dt, int(iterations), node_fixed=rows.nodes(snapshot['fixed']),
                         external_force=applied[rows.members], device=device)
        rows.place(new_arc, result.arc_length)
        rows.place(new_speed, result.relative_speed)
        rows.place(velocity, result.velocity)
        rows.place(pair, result.pair_impulse)
        rows.place_nodes(force, result.node_impulse / dt)
    solver.load(snapshot['node_id'], force=force)
    return {'arc': new_arc, 'speed': new_speed, 'velocity': velocity.astype(np.asarray(arc).dtype),
            'pair_impulse': pair, 'node_force': force}
