"""Sliders on a reeled cable switched on as a cable term: before the step the sliders advance on the material
marks of the frozen committed chain with the reel speed of its last segment, the free-node impulses reach the
external force of the bound frame and the slider and reel state are kept."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_sliding_mass import FORCE, sliders, stepped
from tests.cable.wiring.test_cable_twist import added


@pytest.mark.simulator
def test_reel_slider_term():
    state = sliders(arc=(1.0, 2.5), cable_slider_speed=(0.25, -0.125),
                    cable_slider_velocity=((0, 0.125, 0), (0.0625, 0, 0)))
    reference = ops.reference('cable_reel_slider')
    lengths = {}

    def call(target, bound, env, slots):
        marks = target['arc'][env, 0, slots]
        speed = bound[env, 0, min(slots[-1], slots[-2]), 11]
        result = reference(marks[None], target['position'][env, 0, slots][None],
                           target['velocity'][env, 0, slots][None], marks[-1] - marks[0], speed,
                           state['cable_slider_arc'][env][None], state['cable_slider_speed'][env][None],
                           state['cable_slider_velocity'][env][None], state['cable_slider_mass'][env][None], FORCE,
                           cases.DT, target['fixed'][env, 0, slots][None])
        lengths[env] = result.length[0]
        return dict(result._asdict(), node_force=result.node_impulse / cases.DT)

    sim = stepped(ops.Use('cable_reel_slider', external_force=FORCE), state,
                  {'arc_length': 'cable_slider_arc', 'relative_speed': 'cable_slider_speed',
                   'slider_velocity': 'cable_slider_velocity'}, call, material=True)
    got = added(sim, 'cable_reel_length')['cable_reel_length']
    assert lengths
    for env, length in lengths.items():
        close(got[env, 0], length)
    assert np.all(np.isfinite(got))
