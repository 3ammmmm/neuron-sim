"""Soft end stops for masses sliding along the committed cable chains: one step of every slider against the
spring-damper buffers at both cable ends before the cable step (``cable_slider_arc``,
``cable_slider_velocity``, ``cable_slider_history``); the buffer reactions join the nodal loads of the coming
step."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _sliders


def run(sim, device, arc, velocity, mass, history, cable, travel, stiffness, damping):
    """``arc`` (env, slider) is the distance from the first live node of the slider's cable, ``velocity``
    (env, slider, 3) its world velocity, ``history`` (env, slider, 2) the damper work of the current
    compression at the first and last end. ``travel``, ``stiffness`` and ``damping`` per end, (2,) or
    (slider, 2), are shared by all environments. Node inverse masses are the ``inv_mass`` controls of the bound
    frame; ``dt`` is the model timestep. Returns the new arc, world velocity and history (written as state),
    the compression and force per slider and end, and the nodal load added to the coming step."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    dt = _sliders.timestep(sim)
    position = snapshot['position']
    inv_mass = _sliders.controls(sim, snapshot)[..., 0]
    count = np.shape(arc)[1]
    stops = [_sliders.per_slider(value, count, (2,), position.dtype) for value in (travel, stiffness, damping)]
    new_arc, new_velocity, new_history = _sliders.copies(arc, velocity, history)
    compression = np.zeros(np.shape(history), position.dtype)
    pushed = np.zeros_like(compression)
    force = np.zeros_like(position)
    for rows in _sliders.riders(solver, snapshot, cable):
        result = ops.run('cable_slider_stop', rows.nodes(position), rows.nodes(snapshot['velocity']),
                         rows.sliders(arc).astype(position.dtype), rows.sliders(velocity), rows.sliders(mass),
                         rows.nodes(inv_mass), *(value[rows.members] for value in stops), dt, rows.sliders(history),
                         rows.nodes(snapshot['fixed']), device=device)
        rows.place(new_arc, result.arc_length)
        rows.place(new_velocity, result.slider_velocity)
        rows.place(new_history, result.history)
        rows.place(compression, result.compression)
        rows.place(pushed, result.force)
        rows.place_nodes(force, result.node_force)
    solver.load(snapshot['node_id'], force=force)
    return {'arc': new_arc, 'velocity': new_velocity, 'history': new_history, 'compression': compression,
            'force': pushed, 'node_force': force}
