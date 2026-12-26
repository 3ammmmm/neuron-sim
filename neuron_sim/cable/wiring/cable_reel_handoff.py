"""Hand-off of sliding masses between the committed cable chains and their end supports as the paid-out
material sweeps past them: one sweep per step before the cable step, with the material addresses
(``cable_slider_arc``), world states (``cable_slider_position``, ``cable_slider_velocity``) and the holding
flags (``cable_slider_held``) of the sliders; the support loads of held masses join the nodal loads of the end
nodes in the coming step."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _sliders


def run(sim, device, arc, speed, position, velocity, held, mass, cable, end, cable_force, external_force):
    """The material interval of a cable is the node ``arc`` of the first and last node of its committed chain in
    material order; the sweep is the ``actual_change`` of the first and last segment of the committed step, so
    the interval before it is that change inward of the committed ends. ``arc`` (env, slider) is a material
    address (a free slider lies inside the interval before the sweep), ``speed`` its signed material speed,
    ``held`` nonzero for a slider held by a support. ``end`` (slider,) assigns each slider to the low (0) or
    high (1) end; ``cable_force`` and ``external_force``, (3,) or (slider, 3), act on a free slider. The end
    supports are the end nodes (exit position and velocity of the committed chain); a held slider is never
    released here; ``dt`` is the model timestep. Returns the new addresses, world positions, velocities and
    holding flags (written as state), the captured flag and the load on the cable per slider, the support
    reaction per cable end (env, cable, end, 3; material order) and the nodal load added to the coming step."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    dt = _sliders.timestep(sim)
    nodes = snapshot['position']
    count = np.shape(arc)[1]
    ends = _sliders.per_slider(end, count, (), np.int32)
    loads = [_sliders.per_slider(value, count, (3,), nodes.dtype) for value in (cable_force, external_force)]
    new_arc, new_position, new_velocity, new_held = _sliders.copies(arc, position, velocity, held)
    captured = np.zeros(np.shape(arc), bool)
    reaction = np.zeros(np.shape(velocity), nodes.dtype)
    support = np.zeros((*nodes.shape[:2], 2, 3), nodes.dtype)
    force = np.zeros_like(nodes)
    for rows in _sliders.riders(solver, snapshot, cable, material=True):
        marks = rows.nodes(snapshot['arc'])
        change = snapshot['actual_change'][rows.env[:, None], rows.cable[:, None], rows.end_segments()]
        interval = np.stack((marks[:, 0], marks[:, -1]), axis=1) - change * np.array([-1, 1], change.dtype)
        tips = rows.ends()
        result = ops.run('cable_reel_handoff', rows.members.astype(np.int32), ends[rows.members],
                         rows.sliders(held) != 0, rows.sliders(arc).astype(np.float32), rows.sliders(position),
                         rows.sliders(velocity), interval, rows.sliders(mass), rows.sliders(speed), change,
                         nodes[rows.env[:, None], rows.cable[:, None], tips],
                         snapshot['velocity'][rows.env[:, None], rows.cable[:, None], tips],
                         *(value[rows.members] for value in loads), dt, device=device)
        rows.place(new_arc, result.arc_length)
        rows.place(new_position, result.position)
        rows.place(new_velocity, result.velocity)
        rows.place(new_held, result.held)
        rows.place(captured, result.captured)
        rows.place(reaction, result.cable_reaction)
        support[rows.env, rows.cable] = result.support_reaction
        force[rows.env[:, None], rows.cable[:, None], tips] += result.support_reaction
    solver.load(snapshot['node_id'], force=force)
    return {'arc': new_arc, 'position': new_position, 'velocity': new_velocity, 'held': new_held,
            'captured': captured, 'cable_reaction': reaction, 'support_reaction': support, 'node_force': force}
