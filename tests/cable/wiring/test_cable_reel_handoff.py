"""Slider hand-off switched on as a cable term: before the step the material sweep of the committed chain
captures sliders at their assigned end, the support reactions reach the external force of the end nodes in
the bound frame and the slider state is kept."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_sliding_mass import FORCE, sliders, stepped

REEL_HANDOFF = dict(end=(0, 1), cable_force=(0, 0, 0), external_force=FORCE)


@pytest.mark.simulator
def test_reel_handoff_term():
    state = sliders(arc=(0.125, 2.0), cable_slider_speed=(-0.25, 0.125), cable_slider_held=(0, 0),
                    cable_slider_velocity=((0, 0.125, 0), (0.0625, 0, 0)))
    reference = ops.reference('cable_reel_handoff')

    def call(target, bound, env, slots):
        marks = target['arc'][env, 0, slots]
        change = target['actual_change'][env, 0, [min(slots[0], slots[1]), min(slots[-1], slots[-2])]]
        interval = np.array([marks[0], marks[-1]]) - change * np.array([-1, 1], change.dtype)
        tips = slots[[0, -1]]
        held, arc = state['cable_slider_held'][env][None] != 0, state['cable_slider_arc'][env][None]
        result = reference(np.arange(2)[None], np.array(REEL_HANDOFF['end'])[None], held, arc,
                           np.zeros((1, 2, 3), np.float32), state['cable_slider_velocity'][env][None], interval[None],
                           state['cable_slider_mass'][env][None], state['cable_slider_speed'][env][None],
                           change[None], target['position'][env, 0, tips][None], target['velocity'][env, 0, tips][None],
                           REEL_HANDOFF['cable_force'], FORCE, cases.DT)
        force = np.zeros((1, len(slots), 3), np.float32)
        force[0, [0, -1]] = result.support_reaction[0]
        return dict(result._asdict(), node_force=force)

    stepped(ops.Use('cable_reel_handoff', **REEL_HANDOFF), state,
            {'arc_length': 'cable_slider_arc', 'position': 'cable_slider_position',
             'velocity': 'cable_slider_velocity', 'held': 'cable_slider_held'}, call, material=True)
