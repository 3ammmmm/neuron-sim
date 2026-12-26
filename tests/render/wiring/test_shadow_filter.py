"""Four-tap PCF shadow maps switched on in the shadow step for the directional and spot lights."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.render.solver import Options
from tests.render.wiring.test_shadow_depth_pass import SPOT, SUN, attached, check, frame, single_maps

BIAS = .002


def test_shadow_filter_map():
    sim = attached(shadow_map='filter', shadow_bias=(BIAS, 0., 0.))
    for _ in range(2):
        sim.step()
        ray = frame(sim)
        matrix, maps = single_maps(sim, ray, (SUN, SPOT))
        expected = ops.reference('shadow_filter')(ray.position, matrix, maps.depth, BIAS, ray.valid).visibility
        check(sim, ray, [SUN, SPOT], expected)


def test_shadow_map_options():
    with pytest.raises(ValueError, match='needs shadows'):
        Options(lighting=True, shadow_map='filter')
    with pytest.raises(ValueError, match='shadow_map is'):
        Options(shadows=True, shadow_map='pcf')
    with pytest.raises(ValueError, match='need a shadow_map'):
        Options(shadows=True, shadow_size=64)
    with pytest.raises(ValueError, match='nonnegative'):
        Options(shadows=True, shadow_map='filter', shadow_bias=(-1., 0., 0.))
    assert np.isclose(Options(shadows=True, shadow_map='filter').shadow_bias, 0).all()
