"""Frictionless masses sliding along the committed cable chains (``cable_slider_arc``, ``cable_slider_speed``):
one step of every slider on the frozen chain before the cable step, whose loads join the nodal loads of the
coming step."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _sliders


def run(sim, device, arc, speed, mass, cable, external_force):
    """``arc`` (env, slider) is the distance from the first live node of the slider's cable, ``speed`` its
    speed relative to the cable, ``mass`` positive; ``external_force`` (3,) or (slider, 3) acts on every
    slider. Mechanically fixed nodes carry no transport velocity; ``dt`` is the model timestep. Returns the new
    arc, speed and world velocity per slider (written as state), the world position per slider and the
    nodal load added to the coming step."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    dt = _sliders.timestep(sim)
    position = snapshot['position']
    new_arc, new_speed = _sliders.copies(arc, speed)
    velocity = np.zeros((*np.shape(arc), 3), position.dtype)
    point = np.zeros_like(velocity)
    force = np.zeros_like(position)
    applied = _sliders.per_slider(external_force, np.shape(arc)[1], (3,), position.dtype)
    for rows in _sliders.riders(solver, snapshot, cable):
        result = ops.run('cable_sliding_mass', rows.nodes(position), rows.nodes(snapshot['velocity']),
                         rows.sliders(arc).astype(position.dtype), rows.sliders(speed), rows.sliders(mass),
                         applied[rows.members], dt, rows.nodes(snapshot['fixed']), device=device)
        rows.place(new_arc, result.arc_length)
        rows.place(new_speed, result.relative_speed)
        rows.place(velocity, result.velocity)
        rows.place(point, result.position)
        rows.place_nodes(force, result.node_force)
    solver.load(snapshot['node_id'], force=force)
    return {'arc': new_arc, 'speed': new_speed, 'velocity': velocity.astype(np.asarray(arc).dtype),
            'position': point, 'node_force': force}
