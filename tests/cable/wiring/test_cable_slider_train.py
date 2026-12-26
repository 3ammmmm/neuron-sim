"""A slider train switched on as a cable term: before the step the sliders of a cable keep their order and
spacing, the exchanged momentum reaches the external force of the bound frame and the slider state is kept."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_sliding_mass import FORCE, sliders, stepped

TRAIN = dict(min_spacing=0.75, iterations=4, external_force=FORCE)


@pytest.mark.simulator
def test_slider_train_term():
    state = sliders(arc=(1.0, 1.25), cable_slider_speed=(0.5, -0.25))
    reference = ops.reference('cable_slider_train')

    def call(target, bound, env, slots):
        result = reference(target['position'][env, 0, slots][None], target['velocity'][env, 0, slots][None],
                           np.arange(2)[None], state['cable_slider_arc'][env][None],
                           state['cable_slider_speed'][env][None], state['cable_slider_mass'][env][None],
                           TRAIN['min_spacing'], cases.DT, TRAIN['iterations'],
                           node_fixed=target['fixed'][env, 0, slots][None], external_force=FORCE)
        return dict(result._asdict(), node_force=result.node_impulse / cases.DT)

    stepped(ops.Use('cable_slider_train', **TRAIN), state,
            {'arc_length': 'cable_slider_arc', 'relative_speed': 'cable_slider_speed',
             'velocity': 'cable_slider_velocity'}, call)
