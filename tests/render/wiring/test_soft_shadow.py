"""PCSS soft shadow maps switched on in the shadow step for the directional and spot lights."""

import pytest

from neuron_sim import ops
from neuron_sim.render.solver import Options
from tests.render.wiring.test_shadow_depth_pass import SPOT, SUN, attached, check, frame, single_maps

BIAS, LIGHT_SIZE = .002, 2.


def test_soft_shadow_map():
    sim = attached(shadow_map='soft', shadow_bias=(BIAS, 0., 0.), light_size=LIGHT_SIZE)
    for _ in range(2):
        sim.step()
        ray = frame(sim)
        matrix, maps = single_maps(sim, ray, (SUN, SPOT))
        expected = ops.reference('soft_shadow')(ray.position, matrix, maps.depth, BIAS, ray.valid, LIGHT_SIZE)
        check(sim, ray, [SUN, SPOT], expected.visibility)


def test_light_size_goes_with_soft():
    with pytest.raises(ValueError, match="shadow_map='soft'"):
        Options(shadows=True, shadow_map='filter', light_size=1.)
