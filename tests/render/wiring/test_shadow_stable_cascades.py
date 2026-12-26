"""World-anchored, texel-snapped cascades: shadow_map='cascade' with fit 'stable'."""

from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.render.wiring.test_cascade_shadow import BIAS, SPLITS, cascade
from tests.render.wiring.test_shadow_depth_pass import SIZE, SUN, attached, check, frame


def test_stable_cascades_map():
    sim = attached(shadow_map='cascade', shadow_bias=(BIAS, 0., 0.), cascade={'splits': SPLITS, 'fit': 'stable'})
    for _ in range(2):
        sim.step()
        ray = frame(sim)
        camera, fitted, expected = cascade(sim, ray, 'stable')
        stable = ops.reference('shadow_stable_cascades')(*camera, SPLITS, (SIZE, SIZE))
        equal(fitted.light_matrix, stable.light_matrix)
        check(sim, ray, [SUN], expected.visibility[..., None])
