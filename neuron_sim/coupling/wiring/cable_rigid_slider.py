"""Rigid sliders on one cable of the cable-rigid link, projected by cable_rigid_slider inside every step.

``Options(link, slider={...})`` switches it on. After the cable advance and the exchange, the slider sweep runs on
the chosen cable's live chain (edges between live nodes keep their rest length, the others get zero and are
skipped) and the COM motion of the bodies. The projected node velocities replace the cable velocities; the
impulses on the bodies join the exchange loads of the step as average forces and torques about their COM, so
the link commits them through the generalized rigid load. The material coordinates of the sliders are the
link's ``slider_arc_length`` state. The operator's own body velocities are not committed.
"""

from copy import copy
from functools import partial
from typing import NamedTuple

import numpy as np

from neuron_sim import ops

KEYS = ('body_id', 'anchor', 'arc_length', 'body_inv_mass', 'inv_inertia')
OPTIONAL = ('active', 'cable')


class Slide(NamedTuple):
    velocity: np.ndarray
    force: np.ndarray
    torque: np.ndarray
    arc_length: np.ndarray


def run(model, slider, current, inv_mass, arc_length, xpos, xquat, body_velocity, omega, step, *, launch=None):
    """Slide one step: grid velocities, body forces and torques to add, and the new material coordinates."""
    cable = int(slider.get('cable', 0))
    live = current['node_id'][:, cable] >= 0
    edges = live[:, :-1] & live[:, 1:]
    rest = np.where(edges, current['reference_length'][:, cable, :edges.shape[1]], 0).astype(np.float32)
    arguments = (current['position'][:, cable], current['velocity'][:, cable], inv_mass[:, cable], rest,
                 xpos, xquat, body_velocity, omega, slider['body_inv_mass'], slider['inv_inertia'],
                 slider['body_id'], slider['anchor'], arc_length, step)
    masks = dict(fixed=current['fixed'][:, cable] | ~live, active=slider.get('active', True))
    if launch is None:
        result = ops.reference('cable_rigid_slider')(*arguments, **masks)
    else:
        unit = ops.locate('cable_rigid_slider', 'kernel')
        data = unit.pack(*arguments, **masks)
        shape = data.position.shape[1], data.xpos.shape[1], data.arc_length.shape[1]
        program = model.cache(('cable_rigid_slider', 'variant', shape), lambda: unit.build(*shape))
        leaf = copy(program)
        leaf.simulate_batch = partial(launch, program)
        result = unit.unpack(leaf.simulate(data))
    velocity = current['velocity'].copy()
    velocity[:, cable] = result.velocity
    return Slide(velocity, result.body_impulse / step, result.angular_impulse / step, result.arc_length)
