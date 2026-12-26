"""Normal-offset, slope-scaled shadow comparison: shadow_map='filter' with a nonzero normal offset or slope scale."""

import pytest

from neuron_sim import ops
from neuron_sim.render.solver import Options
from tests.render.wiring.test_shadow_depth_pass import SPOT, SUN, attached, check, frame, single_maps

BIAS = (.001, .01, 1.)


def test_shadow_receiver_map():
    sim = attached(shadow_map='filter', shadow_bias=BIAS)
    for _ in range(2):
        sim.step()
        ray = frame(sim)
        matrix, maps = single_maps(sim, ray, (SUN, SPOT))
        constant, offset, slope = BIAS
        expected = ops.reference('shadow_receiver')(
            ray.position, ray.data.raster_normal.astype(ray.position.dtype), matrix, maps.depth, ray.valid,
            normal_offset=offset, bias=constant, slope_scale=slope).visibility
        check(sim, ray, [SUN, SPOT], expected)


def test_receiver_bias_goes_with_filter():
    with pytest.raises(ValueError, match="shadow_map='filter'"):
        Options(shadows=True, shadow_map='soft', shadow_bias=(0., .01, 0.))
