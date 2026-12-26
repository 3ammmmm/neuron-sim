"""Soft slider end stops switched on as a cable term: before the step the sliders near the cable ends are pushed
back, the buffer reactions reach the external force of the bound frame and the slider state is kept."""

import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_sliding_mass import sliders, stepped

STOPS = dict(travel=(0.5, 0.75), stiffness=(2.0, 3.0), damping=(0.25, 0.125))


@pytest.mark.simulator
def test_slider_stop_term():
    state = sliders(arc=(0.25, 3.0), cable_slider_velocity=((0.125, 0, 0), (-0.25, 0.0625, 0)))
    reference = ops.reference('cable_slider_stop')

    def call(target, bound, env, slots):
        return reference(target['position'][env, 0, slots][None], target['velocity'][env, 0, slots][None],
                         state['cable_slider_arc'][env][None], state['cable_slider_velocity'][env][None],
                         state['cable_slider_mass'][env][None], bound[env, 0, slots, 0][None], STOPS['travel'],
                         STOPS['stiffness'], STOPS['damping'], cases.DT, 0, target['fixed'][env, 0, slots][None])

    stepped(ops.Use('cable_slider_stop', **STOPS), state,
            {'arc_length': 'cable_slider_arc', 'slider_velocity': 'cable_slider_velocity',
             'history': 'cable_slider_history'}, call)
