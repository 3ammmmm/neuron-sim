"""Masses sliding along reeled cables: one step of every slider on the frozen committed chain before the cable
step, with the material addresses of the sliders (``cable_slider_arc``) on the node marks of the chain and
the paid-out length of the reel (``cable_reel_length``); the impulses on the free nodes join the nodal loads of
the coming step."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _sliders


def run(sim, device, arc, speed, velocity, mass, cable, length, external_force):
    """Every cable with sliders is a reel that pays out at its high material end: the material marks are the
    node ``arc`` of the committed chain in increasing material order, ``length`` (env, cable) the paid-out
    length from the first mark (limited to the span of the marks) and the reel speed the ``speed`` control of
    the bound frame on the last segment. ``arc`` (env, slider) is a material address within the marks,
    ``speed`` the speed relative to the cable, ``velocity`` (env, slider, 3) the world velocity;
    ``external_force`` (3,) or (slider, 3) is shared by all environments; ``dt`` is the model timestep. Returns
    the new addresses, speeds, world velocities and paid-out lengths (written as state), the world position
    and active flag per slider, the impulse on the supports per slider and the nodal load (free-node impulse
    over ``dt``) added to the coming step."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    dt = _sliders.timestep(sim)
    position = snapshot['position']
    reel = _sliders.controls(sim, snapshot)[..., 11]
    new_arc, new_speed, new_velocity, new_length = _sliders.copies(arc, speed, velocity, length)
    point = np.zeros(np.shape(velocity), position.dtype)
    support = np.zeros_like(point)
    active = np.zeros(np.shape(arc), bool)
    force = np.zeros_like(position)
    applied = _sliders.per_slider(external_force, np.shape(arc)[1], (3,), position.dtype)
    for rows in _sliders.riders(solver, snapshot, cable, material=True):
        marks = rows.nodes(snapshot['arc'])
        paid = np.minimum(np.asarray(length)[rows.env, rows.cable], marks[:, -1] - marks[:, 0])
        result = ops.run('cable_reel_slider', marks, rows.nodes(position), rows.nodes(snapshot['velocity']), paid,
                         reel[rows.env, rows.cable, rows.end_segments()[:, 1]], rows.sliders(arc),
                         rows.sliders(speed), rows.sliders(velocity), rows.sliders(mass), applied[rows.members], dt,
                         rows.nodes(snapshot['fixed']), device=device)
        new_length[rows.env, rows.cable] = result.length
        rows.place(new_arc, result.arc_length)
        rows.place(new_speed, result.relative_speed)
        rows.place(new_velocity, result.slider_velocity)
        rows.place(point, result.slider_position)
        rows.place(support, result.support_impulse)
        rows.place(active, result.active)
        rows.place_nodes(force, result.node_impulse / dt)
    solver.load(snapshot['node_id'], force=force)
    return {'arc': new_arc, 'speed': new_speed, 'velocity': new_velocity, 'length': new_length, 'position': point,
            'active': active, 'support_impulse': support, 'node_force': force}
