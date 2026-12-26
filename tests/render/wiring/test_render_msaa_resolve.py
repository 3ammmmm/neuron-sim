"""Multisampling switched on in the lighting step: render_msaa_resolve averages the lit samples of each pixel."""

import numpy as np
import pytest
from numpy.testing import assert_allclose as close
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.render.solver import Options
from neuron_sim.render.wiring import render_msaa_resolve
from tests.render.wiring.test_raster_clip import light_step_on_host, lit, posed


def resolved(sim, positions):
    """render_msaa_resolve of the raster and lighting passes at each position, on the state the next step renders."""
    state = posed(sim)
    rgb, depth, geomid = [], [], []
    for position in positions:
        model = render_msaa_resolve.model(sim._model.cast(state.dtype), position)
        frame = ops.reference('raster')(model, state)
        rgb.append(ops.reference('render_light_step')(model, frame).raster_rgb)
        depth.append(frame.raster_depth)
        geomid.append(frame.raster_geomid)
    rgb, depth, geomid = np.stack(rgb, -2), np.stack(depth, -1), np.stack(geomid, -1)
    return ops.reference('render_msaa_resolve')(rgb, geomid >= 0, depth, geomid, np.where(geomid >= 0, 0, -1),
                                                 np.zeros(3, rgb.dtype))


def test_render_msaa_resolve_step():
    sim, plain = lit(samples=2), lit()
    positions = render_msaa_resolve.table(2)
    equal(positions, [[.25, .25], [.75, .25], [.25, .75], [.75, .75]])
    for _ in range(2):
        expected = resolved(sim, positions)
        sim.step()
        plain.step()
        close(sim.read('raster_rgb')['raster_rgb'], expected.linear_rgb, rtol=1e-6, atol=1e-6)
        assert np.any((expected.coverage > 0) & (expected.coverage < 1))
        for name in ('raster_depth', 'raster_geomid', 'raster_normal'):
            equal(sim.read(name)[name], plain.read(name)[name])


def test_render_msaa_resolve_centre():
    sim, plain = lit(samples=np.array([[.5, .5]])), lit()
    sim.step()
    plain.step()
    close(sim.read('raster_rgb')['raster_rgb'], plain.read('raster_rgb')['raster_rgb'], rtol=1e-6, atol=1e-6)


def test_render_msaa_resolve_options():
    assert render_msaa_resolve.table(1) is None
    with pytest.raises(ValueError, match='samples needs lighting'):
        Options(shadows=True, samples=2)
    with pytest.raises(ValueError, match='at least 1'):
        Options(lighting=True, samples=0)
    with pytest.raises(ValueError, match=r'\[0, 1\)'):
        Options(lighting=True, samples=np.array([[1., .5]]))


@pytest.mark.simulator
def test_render_msaa_resolve_on_the_simulator():
    light_step_on_host(samples=2)
